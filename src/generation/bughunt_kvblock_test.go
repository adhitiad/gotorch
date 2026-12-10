package generation

import (
	"context"
	"errors"
	"testing"
	"time"

	"github.com/adhitiad/gotorch/src/errs"
	"github.com/adhitiad/gotorch/src/memory"
)

// Bug hunt: Reserve dengan tokens*bytesPerToken overflow harus error,
// bukan reservasi gratis dari byte count yang wrap ke nol.
func TestBughuntKVBlockReserveOverflow(t *testing.T) {
	alloc := NewKVBlockAllocator(KVBlockConfig{BlockTokens: 16}, nil)
	if _, err := alloc.Reserve(context.Background(), 1<<62, 1<<62); !errors.Is(err, errs.ErrShapeOverflow) {
		t.Fatalf("overflow reserve err=%v, want ErrShapeOverflow", err)
	}
}

// Bug hunt: grant sebagian dari budget bounded tidak boleh diterima
// sebagai reservasi penuh.
func TestBughuntKVBlockPartialGrantRejected(t *testing.T) {
	budget, err := memory.NewBudget(memory.BudgetConfig{
		Limits: memory.BudgetLimits{KVCacheBytes: 64},
		Policy: memory.PressureBound,
	})
	if err != nil {
		t.Fatal(err)
	}
	alloc := NewKVBlockAllocator(KVBlockConfig{BlockTokens: 16}, budget)
	// 1 blok = 16 token * 8 byte = 128 byte > limit 64: grant sebagian.
	if _, err := alloc.Reserve(context.Background(), 16, 8); !errors.Is(err, memory.ErrMemoryLimit) {
		t.Fatalf("partial grant err=%v, want ErrMemoryLimit", err)
	}
	if used, _ := alloc.Stats(); used != 0 {
		t.Fatalf("used=%d after rejected partial grant, want 0", used)
	}
}

// Bug hunt: Reserve yang terblokir di antrean budget queue tidak boleh
// menahan mutex allocator sehingga Release (yang membebaskan budget)
// deadlock.
func TestBughuntKVBlockReserveDoesNotDeadlockRelease(t *testing.T) {
	budget, err := memory.NewBudget(memory.BudgetConfig{
		Limits: memory.BudgetLimits{KVCacheBytes: 128},
		Policy: memory.PressureQueue,
	})
	if err != nil {
		t.Fatal(err)
	}
	alloc := NewKVBlockAllocator(KVBlockConfig{BlockTokens: 16}, budget)
	first, err := alloc.Reserve(context.Background(), 16, 8)
	if err != nil {
		t.Fatal(err)
	}
	done := make(chan error, 1)
	go func() {
		second, err := alloc.Reserve(context.Background(), 16, 8)
		if err == nil {
			_ = second.Release()
		}
		done <- err
	}()
	time.Sleep(100 * time.Millisecond) // Reserve kedua kini terblokir di antrean budget
	if err := first.Release(); err != nil {
		t.Fatal(err)
	}
	select {
	case err := <-done:
		if err != nil {
			t.Fatalf("second reserve after release: %v", err)
		}
	case <-time.After(3 * time.Second):
		t.Fatal("Reserve deadlocked against Release (allocator mutex held across budget Reserve)")
	}
}
