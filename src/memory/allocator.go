package memory

import (
	"context"
	"fmt"
	"sync"
	"sync/atomic"

	"github.com/adhitiad/gotorch/src/errs"
	"github.com/adhitiad/gotorch/src/storage"
)

// BudgetAllocator adalah storage.Allocator yang mereservasi setiap
// alokasi dari Budget sebelum allocator fallback dijalankan, dan
// melepas reservasi saat handle terakhir dari alokasi itu di-release.
// Dipakai untuk jalur alokasi eksplisit (tensor.NewTensorWithAllocator);
// jalur aritmetika tensor internal yang mengalokasikan sendiri tidak
// melewati allocator ini (lihat MEMORY_MODEL).
type BudgetAllocator struct {
	budget   *Budget
	category MemoryCategory
	fallback storage.Allocator
}

// NewBudgetAllocator membuat allocator berbudget. Fallback nil berarti
// heap allocator. Kategori kosong berarti MemoryActivations.
func NewBudgetAllocator(budget *Budget, category MemoryCategory, fallback storage.Allocator) (*BudgetAllocator, error) {
	if budget == nil {
		return nil, fmt.Errorf("%w: budget allocator requires a budget", errs.ErrInvalidArgument)
	}
	if category == "" {
		category = MemoryActivations
	}
	if !validMemoryCategory(category) {
		return nil, fmt.Errorf("%w: unknown memory category %q", errs.ErrInvalidArgument, category)
	}
	if fallback == nil {
		fallback = storage.NewHeapAllocator()
	}
	return &BudgetAllocator{budget: budget, category: category, fallback: fallback}, nil
}

type budgetShared struct {
	refs        atomic.Int64
	reservation *Reservation
}

// Allocate mereservasi size byte lalu mengalokasikan dari fallback.
// Kegagalan alokasi fallback melepas reservasi kembali.
func (a *BudgetAllocator) Allocate(ctx context.Context, size int64) (storage.Storage, error) {
	if a == nil || a.budget == nil {
		return nil, errs.ErrInvalidArgument
	}
	if size < 0 {
		return nil, fmt.Errorf("%w: allocation size must be non-negative", errs.ErrInvalidArgument)
	}
	reservation, err := a.budget.Reserve(ctx, a.category, size)
	if err != nil {
		return nil, err
	}
	if !reservation.Satisfied() {
		// Policy bounded dapat memberikan grant sebagian; alokasi penuh
		// dengan reservasi sebagian akan membuat akuntansi budget bocor.
		_ = reservation.Release()
		return nil, fmt.Errorf("%w: %s budget grant %d of %d bytes", ErrMemoryLimit, a.category, reservation.Bytes(), size)
	}
	handle, err := a.fallback.Allocate(ctx, size)
	if err != nil {
		_ = reservation.Release()
		return nil, err
	}
	if handle == nil {
		_ = reservation.Release()
		return nil, fmt.Errorf("%w: fallback allocator returned nil handle", errs.ErrInvalidState)
	}
	shared := &budgetShared{reservation: reservation}
	shared.refs.Store(1)
	return &budgetStorage{inner: handle, shared: shared}, nil
}

type budgetStorage struct {
	mu       sync.Mutex
	inner    storage.Storage
	shared   *budgetShared
	released bool
}

// DirectBytes mengimplementasikan storage.DirectAccess dengan
// mendelegasikan ke storage dasar bila ia mendukungnya. Tanpa ini
// sibling retain atas alokasi berbudget invisible terhadap penjaga
// aliasing compute (storagesOverlap hanya melihat pointer wrapper).
func (s *budgetStorage) DirectBytes() ([]byte, bool) {
	if s.isReleased() {
		return nil, false
	}
	direct, ok := s.inner.(storage.DirectAccess)
	if !ok {
		return nil, false
	}
	return direct.DirectBytes()
}

// ReadAt meneruskan ke storage dasar.
func (s *budgetStorage) ReadAt(p []byte, off int64) (int, error) {
	if s.isReleased() {
		return 0, errs.ErrStorageReleased
	}
	return s.inner.ReadAt(p, off)
}

// WriteAt meneruskan ke storage dasar.
func (s *budgetStorage) WriteAt(p []byte, off int64) (int, error) {
	if s.isReleased() {
		return 0, errs.ErrStorageReleased
	}
	return s.inner.WriteAt(p, off)
}

// Size meneruskan ke storage dasar.
func (s *budgetStorage) Size() int64 {
	if s.isReleased() {
		return 0
	}
	return s.inner.Size()
}

func (s *budgetStorage) isReleased() bool {
	s.mu.Lock()
	defer s.mu.Unlock()
	return s.released
}

// Retain membuat handle baru atas alokasi yang sama; reservasi budget
// tetap terpasang sampai SEMUA handle wrapper di-release. Refcount
// dinaikkan SEBELUM inner.Retain (di bawah kunci yang sama dengan
// penandaan released) agar Release konkuren tidak dapat melepas
// reservasi di antara pemeriksaan dan penambahan referensi.
func (s *budgetStorage) Retain() (storage.Storage, error) {
	s.mu.Lock()
	if s.released {
		s.mu.Unlock()
		return nil, errs.ErrStorageReleased
	}
	s.shared.refs.Add(1)
	retained, err := s.inner.Retain()
	s.mu.Unlock()
	if err != nil {
		if s.shared.refs.Add(-1) == 0 {
			_ = s.shared.reservation.Release()
		}
		return nil, err
	}
	return &budgetStorage{inner: retained, shared: s.shared}, nil
}

// Release melepas handle ini; reservasi budget dilepas tepat saat
// handle wrapper terakhir dari alokasi dilepas.
func (s *budgetStorage) Release() error {
	s.mu.Lock()
	if s.released {
		s.mu.Unlock()
		return errs.ErrStorageReleased
	}
	s.released = true
	s.mu.Unlock()
	err := s.inner.Release()
	if s.shared.refs.Add(-1) == 0 {
		_ = s.shared.reservation.Release()
	}
	return err
}
