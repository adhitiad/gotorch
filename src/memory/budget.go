package memory

import (
	"context"
	"fmt"
	"sync"

	"github.com/adhitiad/gotorch/src/errs"
)

// MemoryCategory mengidentifikasi kelas penggunaan memori yang dianggarkan.
type MemoryCategory string

const (
	MemoryHeap          MemoryCategory = "heap"
	MemoryMappedVirtual MemoryCategory = "mapped_virtual"
	MemoryCache         MemoryCategory = "cache"
	MemoryWorkspace     MemoryCategory = "workspace"
	MemoryKVCache       MemoryCategory = "kv_cache"
	MemoryRequestStage  MemoryCategory = "request_staging"
	MemoryActivations   MemoryCategory = "activations"
)

// PressurePolicy menentukan perilaku saat anggaran terlampaui.
type PressurePolicy string

const (
	PressureReject PressurePolicy = "reject"
	PressureQueue  PressurePolicy = "queue"
	PressureEvict  PressurePolicy = "evict_idle_cache"
	PressureBound  PressurePolicy = "bounded_materialization"
)

// BudgetLimits adalah batas per kategori. Nol berarti tanpa batas kategori itu.
type BudgetLimits struct {
	HeapBytes          int64
	MappedVirtualBytes int64
	CacheBytes         int64
	WorkspaceBytes     int64
	KVCacheBytes       int64
	RequestStaging     int64
	ActivationsBytes   int64
}

// BudgetUsage adalah pemakaian saat ini per kategori.
type BudgetUsage struct {
	HeapBytes          int64
	MappedVirtualBytes int64
	CacheBytes         int64
	WorkspaceBytes     int64
	KVCacheBytes       int64
	RequestStaging     int64
	ActivationsBytes   int64
}

// BudgetStats adalah snapshot observability budget.
type BudgetStats struct {
	Limits             BudgetLimits
	Usage              BudgetUsage
	HighWater          BudgetUsage
	Reservations       uint64
	Releases           uint64
	FailedReservations uint64
	Evictions          uint64
	Grows              uint64
	// Waiting adalah jumlah pemanggil Reserve(policy queue) yang sedang menunggu.
	Waiting int
	Policy  PressurePolicy
}

// Budget melacak reservasi memori per kategori dengan batas eksplisit.
// Perilaku saat anggaran terlampaui ditentukan PressurePolicy:
//   - reject: Reserve gagal seketika dengan ErrMemoryLimit.
//   - queue: Reserve menunggu (menghormati ctx) sampai reservasi yang
//     berjalan dilepas; antrean FIFO per kategori. Permintaan yang lebih
//     besar dari limit total langsung gagal karena tidak akan pernah muat.
//   - evict_idle_cache: Reserve mencoba membebaskan ruang lewat OnEvict,
//     lalu gagal bila masih tidak muat.
//   - bounded_materialization: Reserve memberikan grant sebagian sebesar
//     ruang yang tersedia; caller memeriksa Bytes()/Requested() dan dapat
//     menaikkan reservasi secara atomik lewat Reservation.Grow.
type Budget struct {
	mu         sync.Mutex
	limits     BudgetLimits
	usage      BudgetUsage
	high       BudgetUsage
	stats      BudgetStatsCounters
	policy     PressurePolicy
	onEvict    func(MemoryCategory, int64) (int64, error)
	waiters    []*budgetWaiter
	maxWaiters int
}

type budgetWaiter struct {
	category MemoryCategory
	bytes    int64
	ch       chan struct{}
}

type BudgetStatsCounters struct {
	reservations uint64
	releases     uint64
	failed       uint64
	evictions    uint64
	grows        uint64
}

// BudgetConfig mengonfigurasi budget dan policy tekanan memori.
type BudgetConfig struct {
	Limits BudgetLimits
	Policy PressurePolicy
	// OnEvict dipanggil hanya pada policy PressureEvict, tanpa mu
	// Budget terpegang, sehingga callback boleh melepaskan reservasi
	// atau memanggil metode Budget lain. Callback dapat dipanggil
	// konkuren dari beberapa Reserve dan harus aman untuk itu. Ia
	// mengembalikan jumlah byte yang benar-benar dibebaskan.
	OnEvict func(MemoryCategory, int64) (int64, error)
	// MaxWaiters membatasi jumlah pemanggil Reserve(policy queue) yang
	// boleh mengantre bersamaan. Nol berarti tanpa batas (tidak
	// disarankan untuk budget yang terekspos ke pemanggil tak tepercaya:
	// antrean tak terbatas adalah vektor kehabisan memori itu sendiri).
	MaxWaiters int
}

// NewBudget membuat budget baru.
func NewBudget(cfg BudgetConfig) (*Budget, error) {
	if err := validateBudgetLimits(cfg.Limits); err != nil {
		return nil, err
	}
	policy := cfg.Policy
	if policy == "" {
		policy = PressureReject
	}
	switch policy {
	case PressureReject, PressureQueue, PressureEvict, PressureBound:
	default:
		return nil, fmt.Errorf("%w: unknown pressure policy %q", errs.ErrInvalidArgument, cfg.Policy)
	}
	if cfg.MaxWaiters < 0 {
		return nil, fmt.Errorf("%w: budget max waiters must be non-negative", errs.ErrInvalidArgument)
	}
	return &Budget{limits: cfg.Limits, policy: policy, onEvict: cfg.OnEvict, maxWaiters: cfg.MaxWaiters}, nil
}

// validMemoryCategory melaporkan apakah kategori termasuk himpunan tertutup
// (string kosong diterima sebagai "default pemanggil").
func validMemoryCategory(category MemoryCategory) bool {
	switch category {
	case "", MemoryHeap, MemoryMappedVirtual, MemoryCache, MemoryWorkspace, MemoryKVCache, MemoryRequestStage, MemoryActivations:
		return true
	default:
		return false
	}
}

func validateBudgetLimits(l BudgetLimits) error {
	vals := []int64{l.HeapBytes, l.MappedVirtualBytes, l.CacheBytes, l.WorkspaceBytes, l.KVCacheBytes, l.RequestStaging, l.ActivationsBytes}
	for _, v := range vals {
		if v < 0 {
			return fmt.Errorf("%w: budget limits must be non-negative", errs.ErrInvalidArgument)
		}
	}
	return nil
}

// Reservation adalah bukti reservasi yang harus dilepas.
type Reservation struct {
	budget    *Budget
	category  MemoryCategory
	bytes     int64
	requested int64
	released  bool
}

// Bytes mengembalikan byte yang saat ini diberikan ke reservasi ini.
func (r *Reservation) Bytes() int64 {
	if r == nil || r.budget == nil {
		return 0
	}
	r.budget.mu.Lock()
	defer r.budget.mu.Unlock()
	if r.released {
		return 0
	}
	return r.bytes
}

// Requested mengembalikan total byte yang diminta saat Reserve (atau
// dinaikkan lewat Grow melampaui permintaan awal).
func (r *Reservation) Requested() int64 {
	if r == nil {
		return 0
	}
	if r.budget != nil {
		r.budget.mu.Lock()
		defer r.budget.mu.Unlock()
	}
	return r.requested
}

// Satisfied melaporkan apakah reservasi diberikan penuh (>= Requested).
// Pada policy bounded_materialization, grant sebagian tidak satisfied.
func (r *Reservation) Satisfied() bool {
	if r == nil {
		return false
	}
	return r.Bytes() >= r.Requested()
}

// Grow menaikkan reservasi secara atomik sebesar additional bila masih muat
// dalam limit kategori. Bila tidak muat, reservasi tidak berubah.
func (r *Reservation) Grow(additional int64) error {
	if r == nil || r.budget == nil {
		return errs.ErrInvalidArgument
	}
	if additional < 0 {
		return fmt.Errorf("%w: grow bytes must be non-negative", errs.ErrInvalidArgument)
	}
	b := r.budget
	b.mu.Lock()
	defer b.mu.Unlock()
	if r.released {
		return fmt.Errorf("%w: reservation already released", errs.ErrInvalidState)
	}
	if additional == 0 {
		return nil
	}
	used, limit, err := b.categoryPtrs(r.category)
	if err != nil {
		return err
	}
	if additional > maxInt64-*used {
		b.stats.failed++
		return ErrMemoryLimit
	}
	if limit > 0 && *used+additional > limit {
		b.stats.failed++
		return fmt.Errorf("%w: %s budget exceeded", ErrMemoryLimit, r.category)
	}
	*used += additional
	r.bytes += additional
	if r.bytes > r.requested {
		r.requested = r.bytes
	}
	b.updateHighWaterLocked(r.category, *used)
	b.stats.grows++
	return nil
}

// Shrink mengurangi reservasi sebesar amount secara atomik. Dipakai
// pemustaka internal (mis. eviction KV) yang mempertahankan reservasi
// parsial pada entri yang menyusut.
func (r *Reservation) Shrink(amount int64) error {
	if r == nil || r.budget == nil {
		return errs.ErrInvalidArgument
	}
	if amount < 0 {
		return fmt.Errorf("%w: shrink bytes must be non-negative", errs.ErrInvalidArgument)
	}
	b := r.budget
	b.mu.Lock()
	defer b.mu.Unlock()
	if r.released {
		return fmt.Errorf("%w: reservation already released", errs.ErrInvalidState)
	}
	if amount == 0 {
		return nil
	}
	if amount > r.bytes {
		return fmt.Errorf("%w: shrink %d exceeds reservation %d bytes", errs.ErrInvalidState, amount, r.bytes)
	}
	used, _, err := b.categoryPtrs(r.category)
	if err != nil {
		return err
	}
	*used -= amount
	r.bytes -= amount
	r.requested -= amount
	if r.requested < 0 {
		r.requested = 0
	}
	return nil
}

// Reserve memesan byte pada kategori. Caller wajib Release saat selesai.
// Pada policy queue, Reserve dapat memblokir sampai reservasi lain dilepas
// atau ctx selesai. Pada policy bounded_materialization, Reserve dapat
// mengembalikan grant sebagian (cek Bytes()/Satisfied()).
func (b *Budget) Reserve(ctx context.Context, category MemoryCategory, bytes int64) (*Reservation, error) {
	if b == nil || nilLike(ctx) {
		return nil, errs.ErrInvalidArgument
	}
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	if bytes < 0 {
		return nil, fmt.Errorf("%w: reservation bytes must be non-negative", errs.ErrInvalidArgument)
	}

	b.mu.Lock()
	if b.policy == PressureQueue && b.hasWaiterForCategoryLocked(category) {
		// Antrean FIFO per kategori: pendatang baru tidak boleh menyalip
		// waiter yang sudah menunggu untuk kategori yang sama.
		return b.reserveQueuedLocked(ctx, category, bytes)
	}
	res, granted, err := b.tryReserveLocked(category, bytes)
	if err != nil {
		b.stats.failed++
		b.mu.Unlock()
		return nil, err
	}
	if granted {
		b.mu.Unlock()
		return res, nil
	}

	// Eviksi dipanggil TANPA mu terpegang: callback boleh melepaskan
	// reservasi lama atau memanggil metode Budget lain. Sesudah callback
	// jumlah byte yang dibebaskan diterapkan di bawah mu dan reservasi
	// dicoba ulang; loop berakhir begitu callback tidak membebaskan apa
	// pun atau error, lalu ditangani kebijakan di bawah.
	if b.policy == PressureEvict && b.onEvict != nil {
		for {
			need, ok := b.evictionNeedLocked(category, bytes)
			if !ok || need <= 0 {
				break
			}
			callback := b.onEvict
			usedPtr, _, catErr := b.categoryPtrs(category)
			if catErr != nil {
				b.stats.failed++
				b.mu.Unlock()
				return nil, catErr
			}
			usedBefore := *usedPtr
			b.mu.Unlock()
			freed, evErr := callback(category, need)
			b.mu.Lock()
			if err := ctx.Err(); err != nil {
				b.stats.failed++
				b.mu.Unlock()
				return nil, err
			}
			if evErr != nil || freed <= 0 {
				break
			}
			// Callback boleh melepaskan reservasi, yang sudah
			// mengurangi usage lewat Release. Hanya selisih yang
			// belum tercatat (freed dikurangi penurunan usage nyata
			// selama callback) yang diterapkan di sini; sisanya
			// adalah accounting ganda.
			usedNow, _, catErr := b.categoryPtrs(category)
			if catErr != nil {
				b.stats.failed++
				b.mu.Unlock()
				return nil, catErr
			}
			alreadyFreed := usedBefore - *usedNow
			if alreadyFreed < 0 {
				alreadyFreed = 0
			}
			remaining := freed - alreadyFreed
			if remaining < 0 {
				remaining = 0
			}
			if err := b.applyEvictionLocked(category, remaining); err != nil {
				b.stats.failed++
				b.mu.Unlock()
				return nil, err
			}
			res, granted, err = b.tryReserveLocked(category, bytes)
			if err != nil {
				b.stats.failed++
				b.mu.Unlock()
				return nil, err
			}
			if granted {
				b.mu.Unlock()
				return res, nil
			}
		}
	}

	switch b.policy {
	case PressureQueue:
		return b.reserveQueuedLocked(ctx, category, bytes)
	default:
		// reject, evict (sudah dicoba di tryReserveLocked), atau bounded
		// tanpa ruang tersisa sama sekali.
		b.stats.failed++
		b.mu.Unlock()
		return nil, fmt.Errorf("%w: %s budget exceeded", ErrMemoryLimit, category)
	}
}

func (b *Budget) hasWaiterForCategoryLocked(category MemoryCategory) bool {
	for _, w := range b.waiters {
		if w.category == category {
			return true
		}
	}
	return false
}

// reserveQueuedLocked mengantrekan pemanggil sampai reservasi penuh dapat
// diberikan atau ctx selesai. Masuk dengan b.mu terpegang; keluar dengan
// b.mu tidak terpegang.
func (b *Budget) reserveQueuedLocked(ctx context.Context, category MemoryCategory, bytes int64) (*Reservation, error) {
	_, limit, err := b.categoryPtrs(category)
	if err != nil {
		b.stats.failed++
		b.mu.Unlock()
		return nil, err
	}
	if limit > 0 && bytes > limit {
		b.stats.failed++
		b.mu.Unlock()
		return nil, fmt.Errorf("%w: %s budget exceeded", ErrMemoryLimit, category)
	}
	if b.maxWaiters > 0 && len(b.waiters) >= b.maxWaiters {
		b.stats.failed++
		b.mu.Unlock()
		return nil, fmt.Errorf("%w: %s budget queue full (%d waiting)", ErrMemoryLimit, category, b.maxWaiters)
	}
	waiter := &budgetWaiter{category: category, bytes: bytes, ch: make(chan struct{}, 1)}
	b.waiters = append(b.waiters, waiter)
	for {
		// b.mu terpegang di awal setiap iterasi: kondisi diperiksa dulu,
		// baru menunggu. Urutan ini mencegah lost wakeup — perubahan
		// keadaan (release/grant/cancel) terjadi di bawah b.mu yang sama,
		// sehingga sinyal apa pun setelah pemeriksaan pasti terkirim ke
		// channel yang sedang ditunggu.
		if b.isHeadWaiterLocked(waiter) {
			res, granted, err := b.tryReserveLocked(category, bytes)
			if err != nil {
				b.removeWaiterLocked(waiter)
				b.stats.failed++
				b.mu.Unlock()
				return nil, err
			}
			if granted {
				b.removeWaiterLocked(waiter)
				b.wakeWaitersLocked()
				b.mu.Unlock()
				return res, nil
			}
		}
		waiter.ch = make(chan struct{}, 1)
		ch := waiter.ch
		b.mu.Unlock()
		select {
		case <-ctx.Done():
			b.mu.Lock()
			b.removeWaiterLocked(waiter)
			b.wakeWaitersLocked()
			b.stats.failed++
			b.mu.Unlock()
			return nil, ctx.Err()
		case <-ch:
			b.mu.Lock()
			continue
		}
	}
}

// evictionNeedLocked menghitung byte yang harus dibebaskan agar
// reservasi bytes muat dalam limit kategori; ok=false bila tidak ada
// limit atau reservasi sudah muat. Dipanggil dengan b.mu terpegang dan
// hanya membaca state.
func (b *Budget) evictionNeedLocked(category MemoryCategory, bytes int64) (int64, bool) {
	used, limit, err := b.categoryPtrs(category)
	if err != nil || limit <= 0 {
		return 0, false
	}
	if *used > maxInt64-bytes {
		return 0, false
	}
	if *used+bytes <= limit {
		return 0, false
	}
	return *used + bytes - limit, true
}

// applyEvictionLocked menerapkan jumlah byte hasil eviksi callback ke
// pemakaian kategori (dibatasi pemakaian saat ini) dan mencatat eviksi.
func (b *Budget) applyEvictionLocked(category MemoryCategory, freed int64) error {
	used, _, err := b.categoryPtrs(category)
	if err != nil {
		return err
	}
	if freed > *used {
		freed = *used
	}
	*used -= freed
	b.stats.evictions++
	return nil
}

// tryReserveLocked mencoba memberikan reservasi penuh (atau grant sebagian
// pada policy bounded) dengan b.mu terpegang. Mengembalikan granted=false
// tanpa error bila anggaran belum mengizinkan reservasi penuh.
func (b *Budget) tryReserveLocked(category MemoryCategory, bytes int64) (*Reservation, bool, error) {
	used, limit, err := b.categoryPtrs(category)
	if err != nil {
		return nil, false, err
	}
	if bytes > maxInt64-*used {
		return nil, false, ErrMemoryLimit
	}
	newUsed := *used + bytes
	if limit > 0 && newUsed > limit {
		// Eviksi (PressureEvict) ditangani pemanggil Reserve di luar
		// lock; fungsi ini tidak pernah memanggil callback dengan mu
		// terpegang.
		if limit > 0 && newUsed > limit {
			if b.policy == PressureBound {
				avail := limit - *used
				if avail <= 0 {
					return nil, false, nil
				}
				*used += avail
				b.updateHighWaterLocked(category, *used)
				b.stats.reservations++
				return &Reservation{budget: b, category: category, bytes: avail, requested: bytes}, true, nil
			}
			return nil, false, nil
		}
	}
	*used = newUsed
	b.updateHighWaterLocked(category, *used)
	b.stats.reservations++
	return &Reservation{budget: b, category: category, bytes: bytes, requested: bytes}, true, nil
}

func (b *Budget) isHeadWaiterLocked(waiter *budgetWaiter) bool {
	for _, w := range b.waiters {
		if w.category == waiter.category {
			return w == waiter
		}
	}
	return false
}

func (b *Budget) removeWaiterLocked(waiter *budgetWaiter) {
	for i, w := range b.waiters {
		if w == waiter {
			b.waiters = append(b.waiters[:i], b.waiters[i+1:]...)
			return
		}
	}
}

// wakeWaitersLocked memberi sinyal non-blocking ke semua waiter. Dipanggil
// setiap kali ruang bebas bertambah atau kepala antrean per kategori berubah.
func (b *Budget) wakeWaitersLocked() {
	for _, w := range b.waiters {
		select {
		case w.ch <- struct{}{}:
		default:
		}
	}
}

func (b *Budget) categoryPtrs(category MemoryCategory) (*int64, int64, error) {
	switch category {
	case MemoryHeap:
		return &b.usage.HeapBytes, b.limits.HeapBytes, nil
	case MemoryMappedVirtual:
		return &b.usage.MappedVirtualBytes, b.limits.MappedVirtualBytes, nil
	case MemoryCache:
		return &b.usage.CacheBytes, b.limits.CacheBytes, nil
	case MemoryWorkspace:
		return &b.usage.WorkspaceBytes, b.limits.WorkspaceBytes, nil
	case MemoryKVCache:
		return &b.usage.KVCacheBytes, b.limits.KVCacheBytes, nil
	case MemoryRequestStage:
		return &b.usage.RequestStaging, b.limits.RequestStaging, nil
	case MemoryActivations:
		return &b.usage.ActivationsBytes, b.limits.ActivationsBytes, nil
	default:
		return nil, 0, fmt.Errorf("%w: unknown memory category %q", errs.ErrInvalidArgument, category)
	}
}

func (b *Budget) updateHighWaterLocked(category MemoryCategory, used int64) {
	set := func(dst *int64) {
		if used > *dst {
			*dst = used
		}
	}
	switch category {
	case MemoryHeap:
		set(&b.high.HeapBytes)
	case MemoryMappedVirtual:
		set(&b.high.MappedVirtualBytes)
	case MemoryCache:
		set(&b.high.CacheBytes)
	case MemoryWorkspace:
		set(&b.high.WorkspaceBytes)
	case MemoryKVCache:
		set(&b.high.KVCacheBytes)
	case MemoryRequestStage:
		set(&b.high.RequestStaging)
	case MemoryActivations:
		set(&b.high.ActivationsBytes)
	}
}

// Release melepas reservasi. Idempotent kedua menghasilkan error.
func (r *Reservation) Release() error {
	if r == nil || r.budget == nil {
		return errs.ErrInvalidArgument
	}
	r.budget.mu.Lock()
	defer r.budget.mu.Unlock()
	if r.released {
		return fmt.Errorf("%w: reservation already released", errs.ErrInvalidState)
	}
	used, _, err := r.budget.categoryPtrs(r.category)
	if err != nil {
		return err
	}
	if r.bytes > *used {
		return fmt.Errorf("%w: reservation accounting underflow", errs.ErrInvalidState)
	}
	*used -= r.bytes
	r.released = true
	r.budget.stats.releases++
	r.budget.wakeWaitersLocked()
	return nil
}

// Stats mengembalikan snapshot budget.
func (b *Budget) Stats() BudgetStats {
	if b == nil {
		return BudgetStats{}
	}
	b.mu.Lock()
	defer b.mu.Unlock()
	return BudgetStats{
		Limits:             b.limits,
		Usage:              b.usage,
		HighWater:          b.high,
		Reservations:       b.stats.reservations,
		Releases:           b.stats.releases,
		FailedReservations: b.stats.failed,
		Evictions:          b.stats.evictions,
		Grows:              b.stats.grows,
		Waiting:            len(b.waiters),
		Policy:             b.policy,
	}
}
