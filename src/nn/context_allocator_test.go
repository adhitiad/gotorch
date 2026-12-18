package nn

import (
	"errors"
	"testing"

	"github.com/adhitiad/gotorch/src/dtype"
	"github.com/adhitiad/gotorch/src/errs"
	"github.com/adhitiad/gotorch/src/memory"
)

// TestContextSetAllocatorRejectsBudget pin bahwa allocator langsung tidak
// dapat menimpa allocator milik budget aktivasi.
func TestContextSetAllocatorRejectsBudget(t *testing.T) {
	ctx, tape, _ := budgetedReLUContext(t, 1<<20)
	defer tape.Close()
	if err := ctx.SetAllocator(nil); !errors.Is(err, errs.ErrInvalidState) {
		t.Fatalf("SetAllocator(nil) dengan budget error = %v, want ErrInvalidState", err)
	}
	pool, err := memory.NewPool(memory.PoolConfig{MaxCachedBytes: 1 << 20})
	if err != nil {
		t.Fatal(err)
	}
	defer pool.Close()
	if err := ctx.SetAllocator(pool); !errors.Is(err, errs.ErrInvalidState) {
		t.Fatalf("SetAllocator(pool) dengan budget error = %v, want ErrInvalidState", err)
	}
}

// TestContextSetAllocatorWithoutBudget pin pemasangan allocator langsung dan
// penggunaannya oleh Context.NewTensor.
func TestContextSetAllocatorWithoutBudget(t *testing.T) {
	tape, err := NewTape()
	if err != nil {
		t.Fatal(err)
	}
	defer tape.Close()
	ctx, err := NewContext(tape)
	if err != nil {
		t.Fatal(err)
	}
	pool, err := memory.NewPool(memory.PoolConfig{MaxCachedBytes: 1 << 20})
	if err != nil {
		t.Fatal(err)
	}
	defer pool.Close()
	if err := ctx.SetAllocator(pool); err != nil {
		t.Fatal(err)
	}
	value, err := ctx.NewTensor(dtype.Float32, 4)
	if err != nil {
		t.Fatal(err)
	}
	if err := value.Close(); err != nil {
		t.Fatal(err)
	}
	if stats := pool.Stats(); stats.Allocations == 0 {
		t.Fatalf("pool tidak dipakai Context.NewTensor: %+v", stats)
	}
}
