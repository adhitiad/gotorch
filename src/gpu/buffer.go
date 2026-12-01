package gpu

import (
	"context"
	"fmt"
	"sync"

	"github.com/adhitiad/gotorch/src/accelerator"
	"github.com/adhitiad/gotorch/src/errs"
)

type noCopy struct{}

func (*noCopy) Lock()   {}
func (*noCopy) Unlock() {}

// DeviceTensor is an adapter-owned reference buffer for serialized tensor
// bytes. It contains no vendor handle, exposes no memory alias, and must be
// closed exactly once by its owner through Close (which is idempotent).
type DeviceTensor struct {
	noCopy      noCopy
	mu          sync.RWMutex
	descriptor  accelerator.BufferDescriptor
	reservation accelerator.ResourceRequest
	owner       *Transferer
	data        []byte
	closed      bool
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
	if b.owner == nil {
		return errs.ErrInvalidState
	}
	err := b.owner.budget.Release(b.reservation)
	b.data = nil
	b.closed = true
	if err != nil {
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
	if b.closed || b.owner == nil {
		return nil, fmt.Errorf("%w: gpu buffer is closed", errs.ErrInvalidState)
	}
	if int64(len(b.data)) != b.descriptor.Bytes {
		return nil, fmt.Errorf("%w: gpu buffer byte count changed", errs.ErrInvalidState)
	}
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	out := make([]byte, len(b.data))
	if err := copyChecked(ctx, out, b.data); err != nil {
		return nil, err
	}
	return out, nil
}

// SnapshotBytes returns a copy of the raw element bytes in the device buffer.
// It honors context cancellation and validates the buffer state.
func (b *DeviceTensor) SnapshotBytes(ctx context.Context) ([]byte, error) {
	return b.snapshotBytes(ctx)
}
