package inference

import (
	"context"
	"sync"

	"github.com/adhitiad/gotorch/src/errs"
	"github.com/adhitiad/gotorch/src/memory"
	"github.com/adhitiad/gotorch/src/tensor"
)

// TensorSource adalah sumber bobot lazy; materialisasi dilakukan saat dibutuhkan.
type TensorSource interface {
	Name() string
	Shape() []int64
	DType() string
	QuantType() string
	Materialize(context.Context) (*tensor.Tensor, error)
}

// RefCountedTensor menyimpan tensor hasil materialisasi dengan refcount logis.
// Caller memakai Acquire/Release cache; saat refcount mencapai nol, cache
// dapat menutup tensor segera atau menahannya sebagai entry idle (dapat
// dipakai ulang/di-evict) sesuai konfigurasi cache.
type RefCountedTensor struct {
	mu          sync.Mutex
	t           *tensor.Tensor
	refs        int64
	bytes       int64
	destroyed   bool
	idlePending bool
	reservation *memory.Reservation
}

func (r *RefCountedTensor) markIdlePending() {
	r.mu.Lock()
	defer r.mu.Unlock()
	r.idlePending = true
}

func (r *RefCountedTensor) clearIdlePending() {
	r.mu.Lock()
	defer r.mu.Unlock()
	r.idlePending = false
}

func (r *RefCountedTensor) isDestroyed() bool {
	r.mu.Lock()
	defer r.mu.Unlock()
	return r.destroyed
}

func (r *RefCountedTensor) setReservation(res *memory.Reservation) {
	r.mu.Lock()
	defer r.mu.Unlock()
	r.reservation = res
}

func (r *RefCountedTensor) takeReservation() *memory.Reservation {
	r.mu.Lock()
	defer r.mu.Unlock()
	res := r.reservation
	r.reservation = nil
	return res
}

func (r *RefCountedTensor) releaseReservation() {
	if res := r.takeReservation(); res != nil {
		_ = res.Release()
	}
}

func NewRefCountedTensor(t *tensor.Tensor) (*RefCountedTensor, error) {
	if t == nil {
		return nil, errs.ErrInvalidArgument
	}
	return &RefCountedTensor{t: t, refs: 1}, nil
}

func (r *RefCountedTensor) Acquire() (*tensor.Tensor, error) {
	r.mu.Lock()
	defer r.mu.Unlock()
	if r.destroyed || r.t == nil {
		return nil, errs.ErrStorageReleased
	}
	r.refs++
	return r.t, nil
}

func (r *RefCountedTensor) Release() error {
	r.mu.Lock()
	if r.destroyed || r.refs <= 0 {
		r.mu.Unlock()
		return errs.ErrStorageReleased
	}
	r.refs--
	if r.refs > 0 {
		r.mu.Unlock()
		return nil
	}
	r.destroyed = true
	t := r.t
	r.t = nil
	r.mu.Unlock()
	if t != nil {
		return t.Close()
	}
	return nil
}

// decRef menurunkan refcount tanpa menutup tensor; dipakai cache untuk
// memutuskan apakah entry menjadi idle atau ditutup/di-evict.
func (r *RefCountedTensor) decRef() (int64, error) {
	r.mu.Lock()
	defer r.mu.Unlock()
	if r.destroyed || r.refs <= 0 {
		return 0, errs.ErrStorageReleased
	}
	r.refs--
	return r.refs, nil
}

// destroy menutup tensor secara permanen (idempotent).
func (r *RefCountedTensor) destroy() {
	r.mu.Lock()
	if r.destroyed {
		r.mu.Unlock()
		return
	}
	r.destroyed = true
	r.refs = 0
	t := r.t
	r.t = nil
	r.mu.Unlock()
	if t != nil {
		_ = t.Close()
	}
}

// Bytes mengembalikan ukuran byte yang dipakai untuk akuntansi idle cache.
func (r *RefCountedTensor) Bytes() int64 {
	r.mu.Lock()
	defer r.mu.Unlock()
	return r.bytes
}

func (r *RefCountedTensor) Refs() int64 {
	r.mu.Lock()
	defer r.mu.Unlock()
	return r.refs
}
