// Package storage provides ownership-aware byte storage contracts and implementations.
// The Pure Go heap allocator is suitable as the portable CPU reference allocator.
package storage

import (
	"context"
	"fmt"
	"io"

	"github.com/adhitiad/gotorch/src/errs"
)

// Storage is one independently releasable handle to a shared allocation.
// Retain must return a new independently releasable handle; Release must release
// only the caller's handle and reject a repeated release with ErrStorageReleased.
// ReadAt and WriteAt must reject use after Release and follow io.ReaderAt/io.WriterAt
// range semantics. Implementations must be safe for concurrent reads and for
// caller-coordinated writes to disjoint byte ranges.
type Storage interface {
	io.ReaderAt
	io.WriterAt
	Size() int64
	Retain() (Storage, error)
	Release() error
}

// Allocator creates storage whose initial handle belongs to the caller.
type Allocator interface {
	Allocate(context.Context, int64) (Storage, error)
}

const maxInt64 = int64(^uint64(0) >> 1)

// ValidateRange checks an offset/length pair without overflowing offset+length.
func ValidateRange(size, offset, length int64) error {
	if size < 0 || offset < 0 || length < 0 {
		return fmt.Errorf("%w: size, offset, and length must be non-negative", errs.ErrInvalidArgument)
	}
	if offset > size || length > size-offset {
		return errs.ErrOutOfBounds
	}
	return nil
}
