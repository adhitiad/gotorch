package generation

import (
	"context"
	"testing"

	"github.com/adhitiad/gotorch/src/dtype"
	"github.com/adhitiad/gotorch/src/tensor"
)

// TestPooledTensorBlockIsZeroedOnReuse mempin bug-hunt D8: blok
// pooled yang di-acquire ulang memenuhi kontrak "kosong (nol)",
// bukan membawa data lease sebelumnya.
func TestPooledTensorBlockIsZeroedOnReuse(t *testing.T) {
	alloc := NewKVBlockAllocator(KVBlockConfig{BlockTokens: 4, MaxBlocks: 4}, nil)
	defer alloc.Close()
	ctx := context.Background()

	first, err := alloc.AcquireTensorBlock(ctx, dtype.Float32, []int64{2})
	if err != nil {
		t.Fatal(err)
	}
	if err := tensor.Write(first.Tensor(), []float32{7, 8}); err != nil {
		t.Fatal(err)
	}
	if err := first.Release(); err != nil {
		t.Fatal(err)
	}

	second, err := alloc.AcquireTensorBlock(ctx, dtype.Float32, []int64{2})
	if err != nil {
		t.Fatal(err)
	}
	defer second.Release()
	values, err := tensor.Read[float32](second.Tensor())
	if err != nil {
		t.Fatal(err)
	}
	if len(values) != 2 || values[0] != 0 || values[1] != 0 {
		t.Fatalf("blok pooled reuse = %v, want [0 0]", values)
	}
}
