package memory

import (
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
	b.wakeWaitersLocked()
	return nil
}
