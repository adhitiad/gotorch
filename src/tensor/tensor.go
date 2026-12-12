package tensor

import (
	"context"
	"fmt"
	"reflect"
	"sync"

	"github.com/adhitiad/gotorch/src/dtype"
	"github.com/adhitiad/gotorch/src/errs"
	"github.com/adhitiad/gotorch/src/shape"
	"github.com/adhitiad/gotorch/src/storage"
)

// noCopy is recognized by go vet's copylocks analyzer.
type noCopy struct{}

func (*noCopy) Lock()   {}
func (*noCopy) Unlock() {}

// Tensor is an owning handle to tensor metadata and storage.
//
// A Tensor must not be copied after first use. Use Retain to obtain another
// independently closable handle. Close is safe to call more than once.
// Mutations through one handle are serialized. Callers must synchronize
// overlapping writes through distinct retained handles or views.
// The zero value owns no memory: methods other than Close return ErrInvalidState.
type Tensor struct {
	noCopy   noCopy
	mu       sync.RWMutex
	metadata Metadata
	storage  storage.Storage
	offset   int64
	closed   bool
}

// NewTensor allocates a zero-initialized contiguous tensor using the Pure Go
// heap allocator. The rank-zero shape (no dimensions) is a one-element scalar.
func NewTensor(elementType dtype.DType, dimensions ...int64) (*Tensor, error) {
	return NewTensorWithAllocator(storage.NewHeapAllocator(), elementType, dimensions...)
}

// NewTensorWithAllocator allocates a zero-initialized contiguous tensor using
// allocator. The returned Tensor owns the allocator's initial storage handle.
func NewTensorWithAllocator(allocator storage.Allocator, elementType dtype.DType, dimensions ...int64) (*Tensor, error) {
	if nilDependency(allocator) {
		return nil, errs.ErrInvalidArgument
	}
	dimensionsShape, err := shape.New(dimensions...)
	if err != nil {
		return nil, err
	}
	metadata, err := NewMetadata(elementType, dimensionsShape)
	if err != nil {
		return nil, err
	}
	size, err := metadata.RequiredBytes()
	if err != nil {
		return nil, err
	}
	handle, err := allocator.Allocate(context.Background(), size)
	if err != nil {
		return nil, fmt.Errorf("tensor: allocate %d bytes: %w", size, err)
	}
	if nilDependency(handle) {
		return nil, fmt.Errorf("%w: allocator returned a nil storage handle", errs.ErrInvalidState)
	}
	actualSize := handle.Size()
	if actualSize != size {
		_ = handle.Release()
		return nil, fmt.Errorf("%w: allocator returned %d bytes, requested %d", errs.ErrInvalidState, actualSize, size)
	}
	return &Tensor{metadata: metadata, storage: handle}, nil
}

// NewTensorFromStorage creates a contiguous tensor over an existing storage
// handle at a byte offset, without allocating new storage. The tensor's
// logical span (offset + required bytes) must fit inside the handle.
//
// Ownership: transferred — the supplied handle's ownership moves to the
// returned tensor, which releases exactly that handle on Close. On error the
// handle stays with the caller. Callers that must keep their own handle alive
// pass handle.Retain() and drop the returned tensor independently; the shared
// allocation then lives until the last handle is released. The tensor is
// retained-shared with respect to other handles over the same allocation:
// writes through one handle are visible through the others.
func NewTensorFromStorage(handle storage.Storage, offset int64, elementType dtype.DType, dimensions ...int64) (*Tensor, error) {
	if nilDependency(handle) {
		return nil, errs.ErrInvalidArgument
	}
	if offset < 0 {
		return nil, fmt.Errorf("%w: storage offset %d must not be negative", errs.ErrInvalidArgument, offset)
	}
	dimensionsShape, err := shape.New(dimensions...)
	if err != nil {
		return nil, err
	}
	metadata, err := NewMetadata(elementType, dimensionsShape)
	if err != nil {
		return nil, err
	}
	size, err := metadata.RequiredBytes()
	if err != nil {
		return nil, err
	}
	if err := storage.ValidateRange(handle.Size(), offset, size); err != nil {
		return nil, fmt.Errorf("tensor: storage span: %w", err)
	}
	// Handle kosong yang sudah di-release berukuran 0 sama seperti
	// handle kosong yang sah, sehingga span nol di atasnya lolos
	// pemeriksaan rentang. Bedakan dengan Retain probe hanya pada
	// jalur ukuran-nol ini: handle live berhasil di-retain (lalu
	// segera dilepas), handle released menolak (regresi D4-5).
	if handle.Size() == 0 {
		retained, err := handle.Retain()
		if err != nil {
			return nil, fmt.Errorf("tensor: storage handle: %w", err)
		}
		if nilDependency(retained) {
			return nil, fmt.Errorf("%w: storage returned a nil retained handle", errs.ErrInvalidState)
		}
		_ = retained.Release()
	}
	return &Tensor{metadata: metadata, storage: handle, offset: offset}, nil
}

// Metadata returns the immutable descriptor for this tensor.
func (t *Tensor) Metadata() (Metadata, error) {
	if t == nil {
		return Metadata{}, errs.ErrInvalidArgument
	}
	t.mu.RLock()
	defer t.mu.RUnlock()
	if t.closed || nilDependency(t.storage) {
		return Metadata{}, errs.ErrInvalidState
	}
	return t.metadata, nil
}

// Storage returns the borrowed storage handle and base byte offset for backend
// dispatch. The caller must not retain the handle beyond the operation that
// borrows it and must treat it as read/write only according to the operation's
// contract.
func (t *Tensor) Storage() (storage.Storage, int64, error) {
	if t == nil {
		return nil, 0, errs.ErrInvalidArgument
	}
	t.mu.RLock()
	defer t.mu.RUnlock()
	if t.closed || nilDependency(t.storage) {
		return nil, 0, errs.ErrInvalidState
	}
	return t.storage, t.offset, nil
}

// Retain returns a new Tensor handle that shares the same allocation but has
// an independent Close lifecycle. Neither handle owns the other's lifetime.
func (t *Tensor) Retain() (*Tensor, error) {
	if t == nil {
		return nil, errs.ErrInvalidArgument
	}
	t.mu.RLock()
	defer t.mu.RUnlock()
	if t.closed || nilDependency(t.storage) {
		return nil, errs.ErrInvalidState
	}
	handle, err := t.storage.Retain()
	if err != nil {
		return nil, fmt.Errorf("tensor: retain storage: %w", err)
	}
	if nilDependency(handle) {
		return nil, fmt.Errorf("%w: storage returned a nil retained handle", errs.ErrInvalidState)
	}
	return &Tensor{
		metadata: t.metadata,
		storage:  handle,
		offset:   t.offset,
	}, nil
}

// Close releases this Tensor's storage handle. It is idempotent. Closing the
// zero value is also safe and makes it permanently closed.
func (t *Tensor) Close() error {
	if t == nil {
		return errs.ErrInvalidArgument
	}
	t.mu.Lock()
	defer t.mu.Unlock()
	if t.closed {
		return nil
	}
	if nilDependency(t.storage) {
		t.closed = true
		return nil
	}
	// Tandai terminal SEBELUM Release: bila Release gagal, tensor
	// tetap tertutup permanen dan Close berikut adalah no-op sukses
	// (idempoten), bukan retry Release yang gagal selamanya
	// (regresi D4-5).
	handle := t.storage
	t.storage = nil
	t.closed = true
	if err := handle.Release(); err != nil {
		return fmt.Errorf("tensor: release storage: %w", err)
	}
	return nil
}

// Valid reports whether this Tensor currently owns an active storage handle.
func (t *Tensor) Valid() bool {
	if t == nil {
		return false
	}
	t.mu.RLock()
	defer t.mu.RUnlock()
	return !t.closed && !nilDependency(t.storage)
}

func (t *Tensor) readAll() ([]byte, error) {
	if t == nil {
		return nil, errs.ErrInvalidArgument
	}
	t.mu.RLock()
	defer t.mu.RUnlock()
	return t.readLogicalBytesLocked()
}

func (t *Tensor) writeAll(data []byte) error {
	if t == nil {
		return errs.ErrInvalidArgument
	}
	t.mu.Lock()
	defer t.mu.Unlock()
	return t.writeLogicalBytesLocked(data)
}

// String mengembalikan diagnostik tensor yang deterministik dan aman dari data.
// Metode ini tidak mengekspos pointer storage atau nilai elemen tensor.
func (t *Tensor) String() string {
	if t == nil {
		return "Tensor{nil}"
	}
	t.mu.RLock()
	defer t.mu.RUnlock()
	if t.closed || nilDependency(t.storage) {
		return "Tensor{valid=false}"
	}
	return fmt.Sprintf(
		"Tensor{dtype=%s, shape=%v, strides=%v, layout=%s, offset=%d, valid=true}",
		t.metadata.DType(),
		t.metadata.Shape().Dims(),
		t.metadata.Strides(),
		t.metadata.Layout(),
		t.offset,
	)
}

func nilDependency(value any) bool {
	if value == nil {
		return true
	}
	v := reflect.ValueOf(value)
	switch v.Kind() {
	case reflect.Chan, reflect.Func, reflect.Interface, reflect.Map, reflect.Pointer, reflect.Slice:
		return v.IsNil()
	default:
		return false
	}
}
