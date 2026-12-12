package gpu

import (
	"context"
	"fmt"
	"sync"
	"sync/atomic"

	"github.com/adhitiad/gotorch/src/accelerator"
	"github.com/adhitiad/gotorch/src/errs"
	"github.com/adhitiad/gotorch/src/storage"
)

type noCopy struct{}

func (*noCopy) Lock()   {}
func (*noCopy) Unlock() {}

// deviceTensorAlloc adalah backing allocation bersama di antara handle
// hasil Retain. Semua akses data (baca/tulis/snapshot/kernel) lewat
// alloc.mu sehingga dua handle dari Retain tidak pernah race pada
// array yang sama. Urutan kunci global di paket ini selalu
// DeviceTensor.mu lalu alloc.mu.
//
// Reservasi budget melekat pada allocation, bukan per handle: hanya
// handle pertama yang memesan, Retain menaikkan refs tanpa memesan
// ulang, dan reservasi dilepas tepat saat refs mencapai nol (drop
// terakhir). Dengan begitu data yang dibagi tidak pernah terhitung
// ganda terhadap budget device.
type deviceTensorAlloc struct {
	mu          sync.RWMutex
	id          uint64
	data        []byte
	reservation accelerator.ResourceRequest
	refs        int
}

// deviceAllocCounter menomori setiap allocation secara monoton untuk
// urutan penguncian deterministik pada borrow multi-buffer (audit
// T42.3-lanjutan/OFF-20261213-002): dua kernel konkuren dengan peran
// handle tertukar tidak dapat deadlock silang.
var deviceAllocCounter atomic.Uint64

func newDeviceTensorAlloc(data []byte, reservation accelerator.ResourceRequest) *deviceTensorAlloc {
	return &deviceTensorAlloc{id: deviceAllocCounter.Add(1), data: data, reservation: reservation, refs: 1}
}

// dropRef melepas satu referensi allocation; reservasi budget hanya
// dilepas pada drop terakhir.
func (a *deviceTensorAlloc) dropRef(owner *Transferer) error {
	a.mu.Lock()
	a.refs--
	last := a.refs <= 0
	reservation := a.reservation
	a.mu.Unlock()
	if !last {
		return nil
	}
	return owner.budget.Release(reservation)
}

// DeviceTensor is an adapter-owned reference buffer for serialized tensor
// bytes. It contains no vendor handle, exposes no memory alias, and must be
// closed exactly once by its owner through Close (which is idempotent).
type DeviceTensor struct {
	noCopy     noCopy
	mu         sync.RWMutex
	descriptor accelerator.BufferDescriptor
	owner      *Transferer
	alloc      *deviceTensorAlloc
	closed     bool
}

var _ accelerator.Buffer = (*DeviceTensor)(nil)

// Descriptor returns an immutable copy of the buffer descriptor.
func (b *DeviceTensor) Descriptor() accelerator.BufferDescriptor {
	if b == nil {
		return accelerator.BufferDescriptor{}
	}
	b.mu.RLock()
	defer b.mu.RUnlock()
	return b.descriptor
}

// Placement returns the explicit placement of the reference buffer.
func (b *DeviceTensor) Placement() accelerator.Placement { return b.Descriptor().Placement }

// Bytes returns the serialized byte count of the reference buffer.
func (b *DeviceTensor) Bytes() int64 { return b.Descriptor().Bytes }

// Close releases the adapter-owned reservation and drops the reference bytes.
// It is safe to call more than once and does not affect caller-owned host data.
func (b *DeviceTensor) Close() error {
	if b == nil {
		return errs.ErrInvalidArgument
	}
	b.mu.Lock()
	defer b.mu.Unlock()
	if b.closed {
		return nil
	}
	if b.owner == nil || b.alloc == nil {
		return errs.ErrInvalidState
	}
	b.closed = true
	if err := b.alloc.dropRef(b.owner); err != nil {
		return fmt.Errorf("release gpu buffer: %w", err)
	}
	return nil
}

func (b *DeviceTensor) snapshotBytes(ctx context.Context) ([]byte, error) {
	if b == nil {
		return nil, errs.ErrInvalidArgument
	}
	if isNilValue(ctx) {
		return nil, fmt.Errorf("%w: context is required", errs.ErrInvalidArgument)
	}
	b.mu.RLock()
	defer b.mu.RUnlock()
	if b.closed || b.owner == nil || b.alloc == nil {
		return nil, fmt.Errorf("%w: gpu buffer is closed", errs.ErrInvalidState)
	}
	b.alloc.mu.RLock()
	defer b.alloc.mu.RUnlock()
	if int64(len(b.alloc.data)) != b.descriptor.Bytes {
		return nil, fmt.Errorf("%w: gpu buffer byte count changed", errs.ErrInvalidState)
	}
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	out := make([]byte, len(b.alloc.data))
	if err := copyChecked(ctx, out, b.alloc.data); err != nil {
		return nil, err
	}
	return out, nil
}

// SnapshotBytes returns a copy of the raw element bytes in the device buffer.
// It honors context cancellation and validates the buffer state.
func (b *DeviceTensor) SnapshotBytes(ctx context.Context) ([]byte, error) {
	return b.snapshotBytes(ctx)
}

// Size returns the size of the buffer in bytes.
func (b *DeviceTensor) Size() int64 {
	if b == nil || b.alloc == nil {
		return 0
	}
	b.mu.RLock()
	defer b.mu.RUnlock()
	b.alloc.mu.RLock()
	defer b.alloc.mu.RUnlock()
	return int64(len(b.alloc.data))
}

// ReadAt reads from the buffer at the given offset.
func (b *DeviceTensor) ReadAt(p []byte, off int64) (int, error) {
	if b == nil {
		return 0, errs.ErrInvalidArgument
	}
	b.mu.RLock()
	defer b.mu.RUnlock()
	if b.closed || b.alloc == nil {
		return 0, fmt.Errorf("%w: gpu buffer is closed", errs.ErrInvalidState)
	}
	b.alloc.mu.RLock()
	defer b.alloc.mu.RUnlock()
	if off < 0 || off > int64(len(b.alloc.data)) {
		return 0, errs.ErrOutOfBounds
	}
	n := copy(p, b.alloc.data[off:])
	return n, nil
}

// WriteAt writes to the buffer at the given offset.
func (b *DeviceTensor) WriteAt(p []byte, off int64) (int, error) {
	if b == nil {
		return 0, errs.ErrInvalidArgument
	}
	b.mu.Lock()
	defer b.mu.Unlock()
	if b.closed || b.alloc == nil {
		return 0, fmt.Errorf("%w: gpu buffer is closed", errs.ErrInvalidState)
	}
	b.alloc.mu.Lock()
	defer b.alloc.mu.Unlock()
	if off < 0 || off > int64(len(b.alloc.data)) {
		return 0, errs.ErrOutOfBounds
	}
	n := copy(b.alloc.data[off:], p)
	return n, nil
}

// Retain returns a new DeviceTensor sharing the same underlying data.
// The new tensor has its own lifecycle and must be closed independently.
func (b *DeviceTensor) Retain() (storage.Storage, error) {
	if b == nil {
		return nil, errs.ErrInvalidArgument
	}
	b.mu.RLock()
	defer b.mu.RUnlock()
	if b.closed || b.owner == nil || b.alloc == nil {
		return nil, fmt.Errorf("%w: gpu buffer is closed or has no owner", errs.ErrInvalidState)
	}
	// Handle baru berbagi alloc yang sama (termasuk mutex-nya)
	// sehingga akses data konkuren lewat handle mana pun
	// tersinkronisasi. Tidak ada reservasi budget baru: allocation
	// yang sama hanya menaikkan refs, reservasi dilepas pada drop
	// terakhir.
	b.alloc.mu.Lock()
	b.alloc.refs++
	b.alloc.mu.Unlock()
	retained := &DeviceTensor{
		descriptor: b.descriptor,
		owner:      b.owner,
		alloc:      b.alloc,
	}
	return retained, nil
}

// Release releases the retained buffer's reservation.
func (b *DeviceTensor) Release() error {
	if b == nil {
		return errs.ErrInvalidArgument
	}
	b.mu.Lock()
	defer b.mu.Unlock()
	if b.closed {
		return nil
	}
	if b.owner == nil || b.alloc == nil {
		return errs.ErrInvalidState
	}
	b.closed = true
	return b.alloc.dropRef(b.owner)
}
