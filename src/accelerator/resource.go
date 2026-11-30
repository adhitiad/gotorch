package accelerator

import (
	"fmt"
	"math"
	"sync"

	"github.com/adhitiad/gotorch/src/errs"
)

const (
	maxAllocationBytes  int64 = 64 << 30
	maxBudgetBuffers          = 4096
	maxBudgetOperations       = 4096
)

// ResourceUsage counts accelerator resources held by one budget.
type ResourceUsage struct {
	Bytes      int64
	Buffers    int
	Operations int
}

// Validate rejects negative or unbounded usage.
func (u ResourceUsage) Validate() error {
	if u.Bytes < 0 || u.Bytes > maxAllocationBytes {
		return fmt.Errorf("%w: usage bytes %d", errs.ErrInvalidArgument, u.Bytes)
	}
	if u.Buffers < 0 || u.Buffers > maxBudgetBuffers {
		return fmt.Errorf("%w: usage buffers %d", errs.ErrInvalidArgument, u.Buffers)
	}
	if u.Operations < 0 || u.Operations > maxBudgetOperations {
		return fmt.Errorf("%w: usage operations %d", errs.ErrInvalidArgument, u.Operations)
	}
	return nil
}

// ResourceLimits bounds one operation workflow. Zero values are invalid so a
// caller cannot accidentally create an unbounded budget.
type ResourceLimits struct {
	MaxBytes      int64
	MaxBuffers    int
	MaxOperations int
}

// Validate rejects zero, negative, or excessive limits.
func (l ResourceLimits) Validate() error {
	if l.MaxBytes <= 0 || l.MaxBytes > maxAllocationBytes {
		return fmt.Errorf("%w: max bytes %d", errs.ErrInvalidArgument, l.MaxBytes)
	}
	if l.MaxBuffers <= 0 || l.MaxBuffers > maxBudgetBuffers {
		return fmt.Errorf("%w: max buffers %d", errs.ErrInvalidArgument, l.MaxBuffers)
	}
	if l.MaxOperations <= 0 || l.MaxOperations > maxBudgetOperations {
		return fmt.Errorf("%w: max operations %d", errs.ErrInvalidArgument, l.MaxOperations)
	}
	return nil
}

// ResourceRequest describes the resources one operation wants to reserve.
// A zero request is valid for metadata-only operations.
type ResourceRequest struct {
	Bytes      int64
	Buffers    int
	Operations int
}

// Validate rejects negative or oversized requests before accounting.
func (r ResourceRequest) Validate() error {
	if r.Bytes < 0 || r.Bytes > maxAllocationBytes {
		return fmt.Errorf("%w: request bytes %d", errs.ErrInvalidArgument, r.Bytes)
	}
	if r.Buffers < 0 || r.Buffers > maxBudgetBuffers {
		return fmt.Errorf("%w: request buffers %d", errs.ErrInvalidArgument, r.Buffers)
	}
	if r.Operations < 0 || r.Operations > maxBudgetOperations {
		return fmt.Errorf("%w: request operations %d", errs.ErrInvalidArgument, r.Operations)
	}
	return nil
}

// Budget tracks current usage against explicit limits. It is instance-local,
// concurrency-safe, and performs no allocation or vendor call.
type Budget struct {
	mu     sync.Mutex
	limits ResourceLimits
	used   ResourceUsage
}

// NewBudget builds a budget with validated limits.
func NewBudget(limits ResourceLimits) (*Budget, error) {
	if err := limits.Validate(); err != nil {
		return nil, err
	}
	return &Budget{limits: limits}, nil
}

// Reserve atomically accepts a request or returns ErrAllocationLimit. It
// checks arithmetic overflow before updating usage.
func (b *Budget) Reserve(request ResourceRequest) error {
	if b == nil {
		return errs.ErrInvalidArgument
	}
	if err := request.Validate(); err != nil {
		return err
	}
	b.mu.Lock()
	defer b.mu.Unlock()
	if b.used.Bytes > math.MaxInt64-request.Bytes {
		return fmt.Errorf("%w: byte accounting overflow", ErrAllocationLimit)
	}
	next := ResourceUsage{
		Bytes:      b.used.Bytes + request.Bytes,
		Buffers:    b.used.Buffers + request.Buffers,
		Operations: b.used.Operations + request.Operations,
	}
	if next.Bytes > b.limits.MaxBytes || next.Buffers > b.limits.MaxBuffers ||
		next.Operations > b.limits.MaxOperations {
		return fmt.Errorf("%w: bytes %d/%d buffers %d/%d operations %d/%d",
			ErrAllocationLimit,
			next.Bytes, b.limits.MaxBytes,
			next.Buffers, b.limits.MaxBuffers,
			next.Operations, b.limits.MaxOperations)
	}
	b.used = next
	return nil
}

// Release returns previously reserved resources. Releasing more than the
// current usage is a state error and leaves the budget unchanged.
func (b *Budget) Release(request ResourceRequest) error {
	if b == nil {
		return errs.ErrInvalidArgument
	}
	if err := request.Validate(); err != nil {
		return err
	}
	b.mu.Lock()
	defer b.mu.Unlock()
	if request.Bytes > b.used.Bytes || request.Buffers > b.used.Buffers ||
		request.Operations > b.used.Operations {
		return fmt.Errorf("%w: release exceeds usage", errs.ErrInvalidState)
	}
	b.used.Bytes -= request.Bytes
	b.used.Buffers -= request.Buffers
	b.used.Operations -= request.Operations
	return nil
}

// Usage returns a snapshot of current usage.
func (b *Budget) Usage() ResourceUsage {
	if b == nil {
		return ResourceUsage{}
	}
	b.mu.Lock()
	defer b.mu.Unlock()
	return b.used
}

// Limits returns the immutable budget limits.
func (b *Budget) Limits() ResourceLimits {
	if b == nil {
		return ResourceLimits{}
	}
	b.mu.Lock()
	defer b.mu.Unlock()
	return b.limits
}
