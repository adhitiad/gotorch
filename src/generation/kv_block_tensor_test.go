package generation

import (
	"context"
	"errors"
	"sync"
	"testing"

	"github.com/adhitiad/gotorch/src/dtype"
	"github.com/adhitiad/gotorch/src/errs"
	"github.com/adhitiad/gotorch/src/memory"
	"github.com/adhitiad/gotorch/src/tensor"
)

func mustBudget(t *testing.T, kvBytes int64) *memory.Budget {
	t.Helper()
	budget, err := memory.NewBudget(memory.BudgetConfig{Limits: memory.BudgetLimits{KVCacheBytes: kvBytes}})
	if err != nil {
		t.Fatalf("NewBudget: %v", err)
	}
	return budget
}

func TestTensorBlockAcquireReleaseReuse(t *testing.T) {
	alloc := NewKVBlockAllocator(KVBlockConfig{BlockTokens: 4, MaxBlocks: 4}, nil)
	defer alloc.Close()
	ctx := context.Background()
	dims := []int64{1, 4, 3}

	block, err := alloc.AcquireTensorBlock(ctx, dtype.Float32, dims)
	if err != nil {
		t.Fatalf("Acquire: %v", err)
	}
	first := block.Tensor()
	values := make([]float32, 12)
	for i := range values {
		values[i] = float32(i + 1)
	}
	if err := tensor.Write(first, values); err != nil {
		t.Fatalf("Write: %v", err)
	}
	if leased, pooled, _ := alloc.TensorBlockStats(); leased != 1 || pooled != 0 {
		t.Fatalf("stats after acquire leased=%d pooled=%d, want 1/0", leased, pooled)
	}
	if err := block.Release(); err != nil {
		t.Fatalf("Release: %v", err)
	}
	if leased, pooled, _ := alloc.TensorBlockStats(); leased != 0 || pooled != 1 {
		t.Fatalf("stats after release leased=%d pooled=%d, want 0/1 (pooling on)", leased, pooled)
	}

	again, err := alloc.AcquireTensorBlock(ctx, dtype.Float32, dims)
	if err != nil {
		t.Fatalf("re-Acquire: %v", err)
	}
	defer again.Release()
	if again.Tensor() != first {
		t.Fatal("expected pooled tensor reuse for identical dtype/dims")
	}
}

func TestTensorBlockMaxBlocksAndBudgetBeforeAlloc(t *testing.T) {
	ctx := context.Background()
	alloc := NewKVBlockAllocator(KVBlockConfig{BlockTokens: 4, MaxBlocks: 1}, nil)
	defer alloc.Close()
	block, err := alloc.AcquireTensorBlock(ctx, dtype.Float32, []int64{1, 4, 3})
	if err != nil {
		t.Fatalf("Acquire 1: %v", err)
	}
	if _, err := alloc.AcquireTensorBlock(ctx, dtype.Float32, []int64{1, 4, 3}); !errors.Is(err, errs.ErrResourceExhausted) {
		t.Fatalf("second acquire past MaxBlocks: got %v, want ErrResourceExhausted", err)
	}
	if err := block.Release(); err != nil {
		t.Fatalf("Release: %v", err)
	}
	// Pooled block tetap dihitung terhadap MaxBlocks, tetapi bisa dipakai ulang.
	reused, err := alloc.AcquireTensorBlock(ctx, dtype.Float32, []int64{1, 4, 3})
	if err != nil {
		t.Fatalf("acquire after release: %v", err)
	}
	_ = reused.Release()

	// Budget lebih kecil dari satu blok: gagal sebelum alokasi, tanpa sisa.
	budget := mustBudget(t, 8)
	budgetAlloc := NewKVBlockAllocator(KVBlockConfig{BlockTokens: 4, MaxBlocks: 8}, budget)
	defer budgetAlloc.Close()
	if _, err := budgetAlloc.AcquireTensorBlock(ctx, dtype.Float32, []int64{1, 4, 3}); !errors.Is(err, memory.ErrMemoryLimit) {
		t.Fatalf("acquire over budget: got %v, want ErrMemoryLimit", err)
	}
	if leased, pooled, _ := budgetAlloc.TensorBlockStats(); leased != 0 || pooled != 0 {
		t.Fatalf("stats after failed acquire leased=%d pooled=%d, want 0/0", leased, pooled)
	}
}

func TestTensorBlockRetainSharing(t *testing.T) {
	alloc := NewKVBlockAllocator(KVBlockConfig{BlockTokens: 4, MaxBlocks: 4}, nil)
	defer alloc.Close()
	ctx := context.Background()
	block, err := alloc.AcquireTensorBlock(ctx, dtype.Float32, []int64{1, 2, 2})
	if err != nil {
		t.Fatalf("Acquire: %v", err)
	}
	if err := tensor.Write(block.Tensor(), []float32{1, 2, 3, 4}); err != nil {
		t.Fatalf("Write: %v", err)
	}
	if err := block.Retain(); err != nil {
		t.Fatalf("Retain: %v", err)
	}
	if err := block.Release(); err != nil {
		t.Fatalf("Release (detach one ref): %v", err)
	}
	// Satu ref masih aktif: tensor tetap bisa dibaca.
	values, err := tensor.Read[float32](block.Tensor())
	if err != nil {
		t.Fatalf("Read after partial release: %v", err)
	}
	if len(values) != 4 || values[3] != 4 {
		t.Fatalf("values = %v, want [1 2 3 4]", values)
	}
	if err := block.Release(); err != nil {
		t.Fatalf("Release (last ref): %v", err)
	}
	if err := block.Retain(); !errors.Is(err, errs.ErrInvalidState) {
		t.Fatalf("Retain pooled block: got %v, want ErrInvalidState", err)
	}
}

func TestKVBlockAllocatorClose(t *testing.T) {
	ctx := context.Background()
	alloc := NewKVBlockAllocator(KVBlockConfig{BlockTokens: 4, MaxBlocks: 4}, nil)
	pooledBlock, err := alloc.AcquireTensorBlock(ctx, dtype.Float32, []int64{1, 4, 2})
	if err != nil {
		t.Fatalf("Acquire pooled: %v", err)
	}
	if err := pooledBlock.Release(); err != nil {
		t.Fatalf("Release pooled: %v", err)
	}
	leasedBlock, err := alloc.AcquireTensorBlock(ctx, dtype.Float32, []int64{1, 2, 2})
	if err != nil {
		t.Fatalf("Acquire leased: %v", err)
	}
	if err := alloc.Close(); err != nil {
		t.Fatalf("Close: %v", err)
	}
	if err := alloc.Close(); err != nil {
		t.Fatalf("second Close must be idempotent: %v", err)
	}
	if leased, pooled, _ := alloc.TensorBlockStats(); leased != 1 || pooled != 0 {
		t.Fatalf("stats after close leased=%d pooled=%d, want 1/0 (leased survives until release)", leased, pooled)
	}
	if _, err := alloc.AcquireTensorBlock(ctx, dtype.Float32, []int64{1, 4, 2}); !errors.Is(err, errs.ErrInvalidState) {
		t.Fatalf("acquire after close: got %v, want ErrInvalidState", err)
	}
	if err := leasedBlock.Release(); err != nil {
		t.Fatalf("Release after allocator close: %v", err)
	}
	if leasedBlock.Tensor() != nil {
		t.Fatal("block released after allocator close must be destroyed (nil tensor)")
	}
}

func TestTensorBlockConcurrentAcquireRelease(t *testing.T) {
	alloc := NewKVBlockAllocator(KVBlockConfig{BlockTokens: 4, MaxBlocks: 16}, nil)
	defer alloc.Close()
	var wg sync.WaitGroup
	errsList := make([]error, 8)
	for g := 0; g < 8; g++ {
		wg.Add(1)
		go func(idx int) {
			defer wg.Done()
			for i := 0; i < 50; i++ {
				block, err := alloc.AcquireTensorBlock(context.Background(), dtype.Float32, []int64{1, 4, 3})
				if err != nil {
					errsList[idx] = err
					return
				}
				if err := tensor.Write(block.Tensor(), []float32{1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12}); err != nil {
					errsList[idx] = err
					_ = block.Release()
					return
				}
				if err := block.Release(); err != nil {
					errsList[idx] = err
					return
				}
			}
		}(g)
	}
	wg.Wait()
	for i, err := range errsList {
		if err != nil {
			t.Fatalf("goroutine %d: %v", i, err)
		}
	}
	if leased, _, _ := alloc.TensorBlockStats(); leased != 0 {
		t.Fatalf("leased after concurrent use = %d, want 0", leased)
	}
}
