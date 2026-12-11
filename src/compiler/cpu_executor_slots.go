package compiler

import (
	"fmt"

	"github.com/adhitiad/gotorch/src/accelerator"
	"github.com/adhitiad/gotorch/src/compute"
	"github.com/adhitiad/gotorch/src/dtype"
	"github.com/adhitiad/gotorch/src/errs"
	"github.com/adhitiad/gotorch/src/tensor"
)

// File ini mengimplementasikan reuse slot MemoryPlan di CPUExecutor
// (follow-up T29.4: dievaluasi sebelumnya, sengaja tidak di-rewire).
//
// Prasyarat reuse per value (semua harus terpenuhi, selain itu fallback ke
// alokasi segar — reuse tidak pernah menghasilkan error baru):
//   - executor memiliki MemoryPlan untuk graph yang sama (WithMemoryPlan);
//   - value bukan graph output dan tidak memiliki AliasConstraint, byte > 0,
//     device eksplisit CPU, backend step keluarga CPU
//     (Reference/SIMD/BLAS), dan step memiliki tepat satu output;
//   - slot pool untuk AllocatorID value memiliki kapasitas >= Bytes value
//     dengan dtype yang sama, tidak sedang disewa value hidup lain, dan
//     producer value ini bergantung transitif pada SETIAP consumer pemegang
//     slot sebelumnya (stepDependsOn — kontrak yang sama dengan alokasi
//     slot di MemoryPlan, sehingga aman juga di bawah RunParallel).
//
// Semantik yang dijaga:
//   - Storage pool hanya berupa heap storage CPU yang sama jenisnya dengan
//     hasil tensor.NewTensor; dispatch dan numerik kernel tidak berubah.
//   - Value output graph dan input pemanggil tidak pernah disewa dari pool,
//     jadi tidak ada aliasing yang terlihat pemanggil antar-run untuk
//     output, dan input tidak pernah tertimpa.
//   - Handle yang diserahkan ke engine adalah retain independen atas
//     storage template pool; menutupnya hanya melepas retain itu. Template
//     ditahan slotTemplatePool (milik executor, atau bersama milik Session
//     antar-run); executor hanya memegang lease sampai Close/detach.
//   - Intermediate yang sudah mati (semua consumer selesai) boleh tertimpa
//     value berikutnya dalam slot yang sama; engine.Outputs() yang dibaca
//     setelah run dapat mengamati aliasing antar-intermediate ini. Ini
//     perubahan perilaku yang disengaja dan didokumentasikan di
//     WithMemoryPlan; jalur yang diserahkan (RunCPU/Session.Run) hanya
//     mengekspos output graph.
//   - Kegagalan step setelah lease: handle lease ditutup executor, slot
//     tetap ditandai terpakai untuk sisa run yang gagal itu (run berhenti),
//     dan lease run berikutnya untuk value yang sama me-reset pembukuan.

// slotBuffer adalah keadaan lease per AllocatorID MemoryPlan pada satu
// executor. Template storage-nya diambil dari slotTemplatePool lewat key;
// buffer ini hanya melacak pemegang terakhir untuk cek dependensi.
type slotBuffer struct {
	key       slotTemplateKey
	busy      bool
	hasLast   bool
	lastValue ValueID
}

// slotCapacity adalah kapasitas maksimum satu slot dari MemoryPlan.
type slotCapacity struct {
	dtype dtype.DType
	bytes int64
	numel int64
	mixed bool // slot berisi dtype berbeda; pool tidak dipakai untuk dtype lain
}

// WithMemoryPlan melampirkan MemoryPlan ke executor dan mengaktifkan reuse
// slot untuk step compute berikutnya. Plan harus berasal dari execution plan
// executor yang sama (graphID sama); selain itu error eksplisit dan executor
// tidak berubah. Panggil sebelum eksekusi dimulai; jangan panggil konkuren
// dengan Execute.
//
// Gerbang profitabilitas: pada pool milik executor sendiri (biaya template
// berulang setiap run), reuse hanya diaktifkan bila total byte hemat
// planner (ReuseFrom terisi) melebihi total kapasitas template slot yang
// memenuhi syarat lease. Pada pool bersama milik Session (biaya template
// sekali per kunci selama umur sesi), hemat apa pun > 0 sudah cukup.
// Bila tidak lolos gerbang, executor tetap berjalan persis seperti tanpa
// MemoryPlan (alokasi segar per step) — ini menjaga graph kecil dengan
// sedikit peluang reuse dari overhead pool.
//
// Kepemilikan: MemoryPlan adalah metadata tak berubah milik pemanggil dan
// tidak pernah ditutup executor. Tensor yang disewa dari pool adalah
// retained-shared atas storage pool executor: engine/pemanggil menutup
// handle yang mereka terima (seperti tensor hasil step biasa), dan executor
// melepas template pool saat Close. Memakai ulang satu executor+engine
// untuk run kedua dapat membuat intermediate run pertama teralias oleh
// intermediate run kedua; output graph dan input pemanggil tidak pernah
// teralias.
func (e *CPUExecutor) WithMemoryPlan(mp *MemoryPlan) (*CPUExecutor, error) {
	if e == nil || e.plan == nil {
		return nil, fmt.Errorf("%w: nil cpu executor", errs.ErrInvalidArgument)
	}
	if mp == nil {
		return nil, fmt.Errorf("%w: nil memory plan", errs.ErrInvalidArgument)
	}
	if mp.graphID != e.plan.graphID {
		return nil, fmt.Errorf("%w: memory plan graph %d does not match executor plan graph %d", errs.ErrInvalidArgument, mp.graphID, e.plan.graphID)
	}
	e.slotMu.Lock()
	defer e.slotMu.Unlock()
	// Pool bersama yang dilampirkan sebelum panggilan ini (Session)
	// dipertahankan; pool milik sendiri dari panggilan sebelumnya ditutup.
	e.detachSlotPoolLocked(true)
	if e.slotPool == nil {
		e.slotPool = newSlotTemplatePool(0)
		e.slotPoolOwned = true
	}
	e.memPlan = mp
	e.stepIndexByID = make(map[NodeID]int, len(mp.steps))
	for i := range mp.steps {
		e.stepIndexByID[mp.steps[i].ID] = i
	}
	e.slotCaps = make(map[int64]slotCapacity)
	for _, vp := range mp.values {
		if vp == nil || vp.AllocatorID < 0 {
			continue
		}
		capacity := e.slotCaps[vp.AllocatorID]
		if capacity.bytes == 0 && !capacity.mixed {
			capacity.dtype = vp.DType
		}
		if capacity.dtype != vp.DType {
			capacity.mixed = true
		}
		if vp.Bytes > capacity.bytes {
			capacity.bytes = vp.Bytes
		}
		if vp.Numel > capacity.numel {
			capacity.numel = vp.Numel
		}
		e.slotCaps[vp.AllocatorID] = capacity
	}
	e.slots = make(map[int64]*slotBuffer)
	e.remaining = make(map[ValueID]int)
	e.heldTemplates = make(map[slotTemplateKey]struct{})
	if !e.slotReuseProfitable(mp) {
		// Tidak menguntungkan untuk graph ini: jangan aktifkan reuse.
		e.memPlan = nil
		e.slotCaps = nil
		e.stepIndexByID = nil
	}
	return e, nil
}

// withSharedSlotPool melampirkan pool template bersama (milik Session)
// ke executor. Harus dipanggil sebelum WithMemoryPlan/execute; pool
// bersama tidak pernah ditutup executor — executor hanya melepas lease
// miliknya. Pool nil diabaikan (perilaku pool milik sendiri lama).
func (e *CPUExecutor) withSharedSlotPool(pool *slotTemplatePool) *CPUExecutor {
	if e == nil || pool == nil {
		return e
	}
	e.slotMu.Lock()
	defer e.slotMu.Unlock()
	e.detachSlotPoolLocked(false)
	e.slotPool = pool
	e.slotPoolOwned = false
	return e
}

// detachSlotPoolLocked melepas lease executor ini dari poolnya: pool milik
// sendiri ditutup penuh; pool bersama hanya melepaskan kepemilikan lease
// executor ini (template tetap hidup untuk run berikutnya) dan, bila
// keepShared, referensi pool dipertahankan untuk WithMemoryPlan berikutnya.
// Memanggilnya dengan slotMu terpegang.
func (e *CPUExecutor) detachSlotPoolLocked(keepShared bool) {
	if e.slotPool == nil {
		e.heldTemplates = nil
		return
	}
	if e.slotPoolOwned {
		e.slotPool.close()
		e.slotPool = nil
		e.slotPoolOwned = false
	} else {
		e.slotPool.releaseAllFor(e)
		if !keepShared {
			e.slotPool = nil
		}
	}
	e.heldTemplates = nil
}

// slotReuseProfitable membandingkan byte hemat planner (value dengan
// ReuseFrom) terhadap biaya template semua slot yang punya value layak
// lease. Dengan pool bersama (shared), biaya template diamortisasi antar
// run sehingga hemat positif apa pun lolos; dengan pool milik sendiri,
// biaya template dibebankan per run.
func (e *CPUExecutor) slotReuseProfitable(mp *MemoryPlan) bool {
	if mp == nil {
		return false
	}
	var saving int64
	eligibleSlot := make(map[int64]bool)
	for _, vp := range mp.values {
		if vp == nil {
			continue
		}
		if vp.ReuseFrom >= 0 {
			saving += vp.Bytes
		}
		if !vp.IsOutput && !vp.AliasConstraint && vp.Bytes > 0 &&
			vp.Device.Kind == accelerator.DeviceKindCPU && vp.AllocatorID >= 0 {
			eligibleSlot[vp.AllocatorID] = true
		}
	}
	if saving <= 0 {
		return false
	}
	if e.slotPool != nil && !e.slotPoolOwned {
		return true
	}
	// Biaya template per slot yang memenuhi syarat (kunci pool per slot):
	// template dibuat sekali per slot per kunci dan hidup selama umur pool.
	var templateCost int64
	for id := range eligibleSlot {
		if capacity, ok := e.slotCaps[id]; ok {
			templateCost += capacity.bytes
		}
	}
	return saving > templateCost
}

// slotState adalah snapshot aman-konkuren dari satu slot pool, untuk uji
// dan diagnostik internal.
type slotState struct {
	capacityBytes int64
	busy          bool
	hasLast       bool
	lastValue     ValueID
}

// slotSnapshot mengembalikan status slot pool saat ini.
func (e *CPUExecutor) slotSnapshot(id int64) (slotState, bool) {
	if e == nil {
		return slotState{}, false
	}
	e.slotMu.Lock()
	defer e.slotMu.Unlock()
	buf, ok := e.slots[id]
	if !ok || buf == nil {
		return slotState{}, false
	}
	capacityBytes := buf.key.capacityBytes
	if capacity, ok := e.slotCaps[id]; ok && capacity.bytes > 0 {
		capacityBytes = capacity.bytes
	}
	return slotState{
		capacityBytes: capacityBytes,
		busy:          buf.busy,
		hasLast:       buf.hasLast,
		lastValue:     buf.lastValue,
	}, true
}

// reuseEligible melaporkan apakah value pada step ini secara prinsip boleh
// disewa dari pool (tanpa memeriksa status slot saat ini).
func (e *CPUExecutor) reuseEligible(step *ExecutionStep, vid ValueID) (*ValuePlan, bool) {
	if e == nil || e.memPlan == nil || step == nil || len(step.Outputs) != 1 {
		return nil, false
	}
	switch step.Backend {
	case compute.BackendReference, compute.BackendSIMD, compute.BackendBLAS:
	default:
		return nil, false
	}
	vp, ok := e.memPlan.values[vid]
	if !ok || vp == nil || vp.AllocatorID < 0 {
		return nil, false
	}
	if vp.IsOutput || vp.AliasConstraint || vp.Bytes <= 0 {
		return nil, false
	}
	if vp.Device.Kind != accelerator.DeviceKindCPU {
		return nil, false
	}
	return vp, true
}

// leaseOutput mencoba menyewa storage slot untuk output step. Kegagalan apa
// pun menghasilkan (nil, false): pemanggil jatuh ke alokasi segar seperti
// perilaku lama. Lease yang berhasil tercatat di remaining/leased sampai
// consumer terakhir value selesai lewat noteStepConsumed.
func (e *CPUExecutor) leaseOutput(step *ExecutionStep, vid ValueID) (*tensor.Tensor, bool) {
	vp, ok := e.reuseEligible(step, vid)
	if !ok {
		return nil, false
	}

	e.slotMu.Lock()
	defer e.slotMu.Unlock()
	if e.memPlan == nil {
		return nil, false
	}
	capacity, hasCapacity := e.slotCaps[vp.AllocatorID]
	if !hasCapacity || capacity.mixed || capacity.dtype != vp.DType || capacity.bytes < vp.Bytes {
		return nil, false
	}
	buf := e.slots[vp.AllocatorID]
	if buf == nil {
		buf = &slotBuffer{key: slotTemplateKey{dtype: capacity.dtype, capacityBytes: capacity.bytes, slot: vp.AllocatorID}}
		e.slots[vp.AllocatorID] = buf
	}
	if buf.key.dtype != vp.DType {
		return nil, false
	}
	if buf.busy && buf.lastValue != vid {
		return nil, false
	}
	if buf.hasLast && buf.lastValue != vid {
		if !e.producerDependsOnAllConsumers(step.ID, buf.lastValue) {
			return nil, false
		}
	}
	if e.slotPool == nil {
		return nil, false
	}
	token := slotLeaseToken{executor: e, slot: vp.AllocatorID, value: vid, valid: true}
	template, ok := e.slotPool.acquire(buf.key, token)
	if !ok || template == nil || !template.Valid() {
		return nil, false
	}
	st, _, err := template.Storage()
	if err != nil {
		e.slotPool.release(buf.key, token)
		return nil, false
	}
	retained, err := st.Retain()
	if err != nil {
		e.slotPool.release(buf.key, token)
		return nil, false
	}
	leased, err := tensor.NewTensorFromStorage(retained, 0, vp.DType, vp.Shape...)
	if err != nil {
		_ = retained.Release()
		e.slotPool.release(buf.key, token)
		return nil, false
	}
	buf.busy = true
	buf.hasLast = true
	buf.lastValue = vid
	if e.remaining == nil {
		e.remaining = make(map[ValueID]int)
	}
	if e.heldTemplates == nil {
		e.heldTemplates = make(map[slotTemplateKey]struct{})
	}
	e.heldTemplates[buf.key] = struct{}{}
	e.remaining[vid] = len(vp.Consumers)
	return leased, true
}
