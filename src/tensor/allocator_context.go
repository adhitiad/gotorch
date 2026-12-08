package tensor

import (
	"context"

	"github.com/adhitiad/gotorch/src/storage"
)

type allocatorContextKey struct{}

// WithAllocator mengembalikan context yang membawa allocator storage
// untuk alokasi tensor yang membaca context (mis. konversi hasil op
// backward). Nilai nil berarti tanpa allocator (heap default).
func WithAllocator(ctx context.Context, allocator storage.Allocator) context.Context {
	if ctx == nil {
		ctx = context.Background()
	}
	if allocator == nil {
		return ctx
	}
	return context.WithValue(ctx, allocatorContextKey{}, allocator)
}

// AllocatorFromContext mengambil allocator dari context, atau nil bila
// tidak ada.
func AllocatorFromContext(ctx context.Context) storage.Allocator {
	if ctx == nil {
		return nil
	}
	if allocator, ok := ctx.Value(allocatorContextKey{}).(storage.Allocator); ok {
		return allocator
	}
	return nil
}
