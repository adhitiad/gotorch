package memory

import (
	"context"
	"errors"
	"sync"
	"testing"

	"github.com/adhitiad/gotorch/src/errs"
)

func TestBudgetAllocatorReserveRetainRelease(t *testing.T) {
	budget, err := NewBudget(BudgetConfig{Limits: BudgetLimits{ActivationsBytes: 10}})
	if err != nil {
		t.Fatal(err)
	}
	allocator, err := NewBudgetAllocator(budget, MemoryActivations, nil)
	if err != nil {
		t.Fatal(err)
	}
	ctx := context.Background()
	handle, err := allocator.Allocate(ctx, 6)
	if err != nil {
		t.Fatal(err)
	}
	if got := budget.Stats().Usage.ActivationsBytes; got != 6 {
		t.Fatalf("usage=%d want 6", got)
	}
	if _, err := allocator.Allocate(ctx, 6); !errors.Is(err, ErrMemoryLimit) {
		t.Fatalf("melebihi anggaran err=%v", err)
	}
	retained, err := handle.Retain()
	if err != nil {
		t.Fatal(err)
	}
	if _, err := handle.WriteAt([]byte("abcdef"), 0); err != nil {
		t.Fatal(err)
	}
	if err := handle.Release(); err != nil {
		t.Fatal(err)
	}
	// Reservasi tetap selama satu handle hidup.
	if got := budget.Stats().Usage.ActivationsBytes; got != 6 {
		t.Fatalf("sesudah satu release usage=%d want 6", got)
	}
	buf := make([]byte, 6)
	if _, err := retained.ReadAt(buf, 0); err != nil || string(buf) != "abcdef" {
		t.Fatalf("read retained=%q err=%v", buf, err)
	}
	if err := retained.Release(); err != nil {
		t.Fatal(err)
	}
	if got := budget.Stats().Usage.ActivationsBytes; got != 0 {
		t.Fatalf("sesudah semua release usage=%d want 0", got)
	}
	if err := retained.Release(); !errors.Is(err, errs.ErrStorageReleased) {
		t.Fatalf("double release err=%v want storage released", err)
	}
	if _, err := allocator.Allocate(ctx, -1); !errors.Is(err, errs.ErrInvalidArgument) {
		t.Fatalf("size negatif err=%v", err)
	}
	// Alokasi nol byte (tensor kosong) valid dan tidak mengubah usage.
	empty, err := allocator.Allocate(ctx, 0)
	if err != nil {
		t.Fatalf("alokasi 0 byte: %v", err)
	}
	if got := budget.Stats().Usage.ActivationsBytes; got != 0 {
		t.Fatalf("usage sesudah alokasi 0=%d want 0", got)
	}
	if err := empty.Release(); err != nil {
		t.Fatal(err)
	}
	if _, err := NewBudgetAllocator(nil, "", nil); err == nil {
		t.Fatal("budget nil harus ditolak")
	}
}

// TestBudgetAllocatorConcurrentRetainRelease membuktikan reservasi tidak
// pernah lepas lebih awal saat Retain/Release berjalan konkuren dari
// handle yang sama (regresi urutan refcount di Retain).
func TestBudgetAllocatorConcurrentRetainRelease(t *testing.T) {
	budget, err := NewBudget(BudgetConfig{Limits: BudgetLimits{ActivationsBytes: 64}})
	if err != nil {
		t.Fatal(err)
	}
	allocator, err := NewBudgetAllocator(budget, MemoryActivations, nil)
	if err != nil {
		t.Fatal(err)
	}
	base, err := allocator.Allocate(context.Background(), 8)
	if err != nil {
		t.Fatal(err)
	}
	var wg sync.WaitGroup
	for i := 0; i < 8; i++ {
		wg.Add(1)
		go func() {
			defer wg.Done()
			for j := 0; j < 50; j++ {
				handle, err := base.Retain()
				if err != nil {
					t.Error(err)
					return
				}
				if err := handle.Release(); err != nil {
					t.Error(err)
					return
				}
			}
		}()
	}
	wg.Wait()
	if got := budget.Stats().Usage.ActivationsBytes; got != 8 {
		t.Fatalf("usage semasa base hidup=%d want 8", got)
	}
	if err := base.Release(); err != nil {
		t.Fatal(err)
	}
	if got := budget.Stats().Usage.ActivationsBytes; got != 0 {
		t.Fatalf("usage akhir=%d want 0", got)
	}
}

func TestBudgetAllocatorBoundedPartialGrantRejected(t *testing.T) {
	budget, err := NewBudget(BudgetConfig{Limits: BudgetLimits{ActivationsBytes: 10}, Policy: PressureBound})
	if err != nil {
		t.Fatal(err)
	}
	allocator, err := NewBudgetAllocator(budget, MemoryActivations, nil)
	if err != nil {
		t.Fatal(err)
	}
	if _, err := allocator.Allocate(context.Background(), 64); !errors.Is(err, ErrMemoryLimit) {
		t.Fatalf("grant sebagian err=%v want ErrMemoryLimit", err)
	}
	if got := budget.Stats().Usage.ActivationsBytes; got != 0 {
		t.Fatalf("usage sesudah tolak grant sebagian=%d want 0", got)
	}
	// Grant penuh tetap berfungsi di bawah policy bounded.
	handle, err := allocator.Allocate(context.Background(), 8)
	if err != nil {
		t.Fatal(err)
	}
	if err := handle.Release(); err != nil {
		t.Fatal(err)
	}
}

func TestBudgetAllocatorContextCancelReservesNothing(t *testing.T) {
	budget, err := NewBudget(BudgetConfig{Limits: BudgetLimits{ActivationsBytes: 100}})
	if err != nil {
		t.Fatal(err)
	}
	allocator, err := NewBudgetAllocator(budget, "", nil)
	if err != nil {
		t.Fatal(err)
	}
	ctx, cancel := context.WithCancel(context.Background())
	cancel()
	if _, err := allocator.Allocate(ctx, 10); !errors.Is(err, context.Canceled) {
		t.Fatalf("err=%v want canceled", err)
	}
	if got := budget.Stats().Usage.ActivationsBytes; got != 0 {
		t.Fatalf("usage=%d want 0 sesudah cancel", got)
	}
}
