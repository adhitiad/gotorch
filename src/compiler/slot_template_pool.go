package compiler

import (
	"sync"

	"github.com/adhitiad/gotorch/src/dtype"
	"github.com/adhitiad/gotorch/src/tensor"
)

// slotTemplatePool adalah pool template storage antar-run untuk slot
// reuse MemoryPlan. Template adalah tensor pool milik pool — tidak pernah
// diserahkan ke engine; handle lease adalah retain independen atas storage
// template. Satu pool dapat dipakai bersama banyak CPUExecutor (mis. semua
// Run dari satu compiler.Session), sehingga template hanya dialokasikan
// sekali per kunci (dtype, kapasitas) selama umur pool, bukan per run.
//
// Kepemilikan lease: acquire menandai template dengan token
// (executor, slot, value). Template yang sedang dipegang token lain —
// termasuk slot lain dengan live-range tumpang tindih pada executor yang
// sama — tidak tersedia (pemanggil jatuh ke alokasi segar); berbagi paksa
// antar slot yang hidup bersamaan akan saling menimpa storage. Pemegang
// melepas lease lewat release setelah consumer terakhir value selesai,
// atau lewat releaseAllFor saat executor ditutup/di-detach — termasuk
// pada jalur gagal, sehingga kegagalan satu run tidak meracuni pool.
// Close pool (terminal) melepas semua template; handle yang sudah
// diserahkan tetap hidup lewat retain masing-masing.
type slotTemplatePool struct {
	mu          sync.Mutex
	entries     map[slotTemplateKey]*slotTemplateEntry
	totalBytes  int64
	budgetBytes int64 // <= 0 berarti tanpa batas retensi (pool milik executor)
	closed      bool
}

// slotTemplateKey mengidentifikasi template berdasarkan dtype, kapasitas
// byte slot, dan AllocatorID slot. Komponen slot menjamin dua slot berbeda
// (termasuk yang live-range-nya tumpang tindih) tidak pernah berbagi satu
// storage dalam satu run — semantik per-slot yang sama dengan pool milik
// executor sebelum pool bersama ada. Dua run dari graph (atau dua graph)
// dengan AllocatorID, dtype, dan kapasitas sama tetap berbagi template
// secara bergiliran antar-run.
type slotTemplateKey struct {
	dtype         dtype.DType
	capacityBytes int64
	slot          int64
}

type slotTemplateEntry struct {
	template *tensor.Tensor
	holder   slotLeaseToken // valid=false berarti bebas
}

// slotLeaseToken mengidentifikasi satu lease template: executor pemilik,
// AllocatorID slotnya, dan value yang sedang menempati slot itu. Lease
// hanya dapat diambil ulang oleh token yang persis sama (retry run yang
// gagal pada executor yang sama); token lain ditolak ke alokasi segar.
type slotLeaseToken struct {
	executor *CPUExecutor
	slot     int64
	value    ValueID
	valid    bool
}

// defaultSlotPoolBudgetBytes adalah batas retensi default pool bersama
// Session: template baru ditolak (lease jatuh ke alokasi segar) bila
// total byte template yang ditahan akan melebihinya.
const defaultSlotPoolBudgetBytes = 256 << 20

func newSlotTemplatePool(budgetBytes int64) *slotTemplatePool {
	return &slotTemplatePool{
		entries:     make(map[slotTemplateKey]*slotTemplateEntry),
		budgetBytes: budgetBytes,
	}
}

// acquire mengembalikan template untuk key, menandainya dimiliki token
// lease. Template yang belum ada dibuat bila muat dalam budget. Kegagalan
// apa pun (pool tertutup, template sedang dipegang token lain — termasuk
// slot lain pada executor yang sama — di atas budget, alokasi gagal)
// menghasilkan ok=false dan pemanggil jatuh ke alokasi segar — tidak
// pernah error baru dan tidak pernah berbagi storage yang sedang hidup.
func (p *slotTemplatePool) acquire(key slotTemplateKey, token slotLeaseToken) (*tensor.Tensor, bool) {
	if p == nil || !token.valid {
		return nil, false
	}
	p.mu.Lock()
	defer p.mu.Unlock()
	if p.closed {
		return nil, false
	}
	if entry, ok := p.entries[key]; ok && entry != nil && entry.template != nil && entry.template.Valid() {
		if !entry.holder.valid || entry.holder == token {
			entry.holder = token
			return entry.template, true
		}
		return nil, false
	} else if ok && entry != nil {
		// Template lama sudah tidak valid (mis. ditutup paksa dari luar
		// pool): lepas akunnya sebelum membuat pengganti agar totalBytes
		// tidak terhitung ganda.
		delete(p.entries, key)
		p.totalBytes -= key.capacityBytes
		if p.totalBytes < 0 {
			p.totalBytes = 0
		}
	}
	if p.budgetBytes > 0 && key.capacityBytes > 0 && p.totalBytes > p.budgetBytes-key.capacityBytes {
		return nil, false
	}
	elemSize, err := key.dtype.Size()
	if err != nil || elemSize <= 0 || key.capacityBytes%elemSize != 0 {
		return nil, false
	}
	numel := key.capacityBytes / elemSize
	template, err := tensor.NewTensor(key.dtype, numel)
	if err != nil || template == nil || !template.Valid() {
		if template != nil {
			_ = template.Close()
		}
		return nil, false
	}
	p.entries[key] = &slotTemplateEntry{template: template, holder: token}
	p.totalBytes += key.capacityBytes
	return template, true
}

// release melepaskan lease token atas key (no-op bila bukan pemiliknya).
func (p *slotTemplatePool) release(key slotTemplateKey, token slotLeaseToken) {
	if p == nil {
		return
	}
	p.mu.Lock()
	defer p.mu.Unlock()
	if entry, ok := p.entries[key]; ok && entry != nil && entry.holder == token {
		entry.holder = slotLeaseToken{}
	}
}

// releaseAllFor melepaskan semua lease yang dipegang executor owner.
func (p *slotTemplatePool) releaseAllFor(owner *CPUExecutor) {
	if p == nil {
		return
	}
	p.mu.Lock()
	defer p.mu.Unlock()
	for _, entry := range p.entries {
		if entry != nil && entry.holder.valid && entry.holder.executor == owner {
			entry.holder = slotLeaseToken{}
		}
	}
}

// close melepas semua template pool secara terminal. Handle lease yang
// sudah diserahkan tetap hidup lewat retain masing-masing.
func (p *slotTemplatePool) close() {
	if p == nil {
		return
	}
	p.mu.Lock()
	defer p.mu.Unlock()
	if p.closed {
		return
	}
	p.closed = true
	for key, entry := range p.entries {
		if entry != nil && entry.template != nil {
			_ = entry.template.Close()
		}
		delete(p.entries, key)
	}
	p.totalBytes = 0
}

// stats mengembalikan jumlah template yang ditahan dan total byte-nya,
// untuk uji dan diagnostik internal.
func (p *slotTemplatePool) stats() (templates int, totalBytes int64, closed bool) {
	if p == nil {
		return 0, 0, true
	}
	p.mu.Lock()
	defer p.mu.Unlock()
	return len(p.entries), p.totalBytes, p.closed
}
