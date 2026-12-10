package storage

import (
	"context"
	"fmt"
	"io"
	"sync"

	"github.com/adhitiad/gotorch/src/errs"
)

// LazyMaterializeFunc menghasilkan seluruh isi byte logis storage pada
// pemanggilan pertama. Implementasi harus mengembalikan tepat size byte.
type LazyMaterializeFunc func() ([]byte, error)

type lazyAllocation struct {
	mu           sync.RWMutex
	data         []byte
	size         int64
	materialize  LazyMaterializeFunc
	once         sync.Once
	matErr       error
	materialized bool
	refs         int64
	released     bool
	// pendingData dan completed hanya ditulis di dalam once.Do dan
	// dibaca sesudah Do kembali (sinkronisasi Once memberikan
	// happens-before); publikasi ke data/materialized dilakukan
	// di bawah mu agar pembaca di bawah RLock tidak berlomba.
	pendingData []byte
	completed   bool
}

func (a *lazyAllocation) ensure() error {
	a.once.Do(func() {
		data, err := a.materialize()
		if err != nil {
			a.matErr = err
			return
		}
		if int64(len(data)) != a.size {
			a.matErr = fmt.Errorf("%w: lazy storage materialized %d bytes, want %d", errs.ErrInvalidState, len(data), a.size)
			return
		}
		a.pendingData = data
		a.completed = true
	})
	if a.matErr != nil {
		return a.matErr
	}
	if !a.completed {
		return fmt.Errorf("%w: lazy storage materialize did not complete", errs.ErrInvalidState)
	}
	a.mu.Lock()
	if !a.materialized {
		a.data = a.pendingData
		a.materialized = true
	}
	a.mu.Unlock()
	return nil
}

type lazyStorage struct {
	mu         sync.RWMutex
	allocation *lazyAllocation
	released   bool
}

// NewLazyStorage membuat storage read-only yang mematerialisasi isinya
// pada akses baca pertama. Size() tidak memicu materialisasi. Handle
// Retain berbagi satu materialisasi yang sama.
func NewLazyStorage(size int64, materialize LazyMaterializeFunc) (Storage, error) {
	if size < 0 {
		return nil, fmt.Errorf("%w: lazy storage size must be non-negative", errs.ErrInvalidArgument)
	}
	if materialize == nil {
		return nil, fmt.Errorf("%w: lazy storage materialize function is nil", errs.ErrInvalidArgument)
	}
	return &lazyStorage{allocation: &lazyAllocation{size: size, materialize: materialize, refs: 1}}, nil
}

// LazyMaterialized melaporkan apakah storage lazy sudah termaterialisasi.
// Storage non-lazy menghasilkan error.
func LazyMaterialized(s Storage) (bool, error) {
	ls, ok := s.(*lazyStorage)
	if !ok || ls == nil {
		return false, fmt.Errorf("%w: not a lazy storage", errs.ErrInvalidArgument)
	}
	ls.mu.RLock()
	a := ls.allocation
	released := ls.released
	ls.mu.RUnlock()
	if released || a == nil {
		return false, errs.ErrStorageReleased
	}
	a.mu.RLock()
	defer a.mu.RUnlock()
	if a.released {
		return false, errs.ErrStorageReleased
	}
	return a.materialized, nil
}

func (s *lazyStorage) allocationHandle() (*lazyAllocation, bool) {
	s.mu.RLock()
	defer s.mu.RUnlock()
	if s.released || s.allocation == nil {
		return nil, true
	}
	return s.allocation, false
}

func (s *lazyStorage) ReadAt(p []byte, off int64) (int, error) {
	if s == nil || off < 0 {
		return 0, errs.ErrInvalidArgument
	}
	a, released := s.allocationHandle()
	if released {
		return 0, errs.ErrStorageReleased
	}
	if err := a.ensure(); err != nil {
		return 0, err
	}
	a.mu.RLock()
	defer a.mu.RUnlock()
	if a.released {
		return 0, errs.ErrStorageReleased
	}
	if off > a.size {
		return 0, io.EOF
	}
	if len(p) == 0 {
		return 0, nil
	}
	if off == a.size {
		return 0, io.EOF
	}
	n := copy(p, a.data[int(off):])
	if n != len(p) {
		return n, io.EOF
	}
	return n, nil
}

func (s *lazyStorage) WriteAt([]byte, int64) (int, error) {
	if s == nil {
		return 0, errs.ErrStorageReleased
	}
	a, released := s.allocationHandle()
	if released {
		return 0, errs.ErrStorageReleased
	}
	a.mu.RLock()
	defer a.mu.RUnlock()
	if a.released {
		return 0, errs.ErrStorageReleased
	}
	return 0, fmt.Errorf("%w: lazy storage is read-only", errs.ErrInvalidArgument)
}

func (s *lazyStorage) Size() int64 {
	if s == nil {
		return 0
	}
	a, released := s.allocationHandle()
	if released {
		return 0
	}
	a.mu.RLock()
	defer a.mu.RUnlock()
	if a.released {
		return 0
	}
	return a.size
}

func (s *lazyStorage) Retain() (Storage, error) {
	if s == nil {
		return nil, errs.ErrStorageReleased
	}
	a, released := s.allocationHandle()
	if released {
		return nil, errs.ErrStorageReleased
	}
	a.mu.Lock()
	defer a.mu.Unlock()
	if a.released || a.refs <= 0 {
		return nil, errs.ErrStorageReleased
	}
	if a.refs == maxInt64 {
		return nil, errs.ErrShapeOverflow
	}
	a.refs++
	return &lazyStorage{allocation: a}, nil
}

func (s *lazyStorage) Release() error {
	if s == nil {
		return errs.ErrStorageReleased
	}
	s.mu.Lock()
	if s.released || s.allocation == nil {
		s.mu.Unlock()
		return errs.ErrStorageReleased
	}
	a := s.allocation
	s.released = true
	s.allocation = nil
	s.mu.Unlock()

	a.mu.Lock()
	defer a.mu.Unlock()
	if a.refs <= 0 {
		return errs.ErrInvalidState
	}
	a.refs--
	if a.refs == 0 {
		clear(a.data)
		a.data = nil
		a.released = true
	}
	return nil
}

// LazyAllocator adalah Allocator yang mengembalikan LazyStorage untuk
// ukuran yang tepat. Ia memungkinkan tensor dibuat dengan storage yang
// belum termaterialisasi lewat NewTensorWithAllocator.
type LazyAllocator struct {
	Size        int64
	Materialize LazyMaterializeFunc
}

// Allocate membuat lazy storage handle baru bila size cocok persis.
func (a LazyAllocator) Allocate(ctx context.Context, size int64) (Storage, error) {
	if nilLike(ctx) {
		return nil, errs.ErrInvalidArgument
	}
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	if size != a.Size {
		return nil, fmt.Errorf("%w: lazy allocator size %d, requested %d", errs.ErrInvalidArgument, a.Size, size)
	}
	return NewLazyStorage(a.Size, a.Materialize)
}
