package memory

import (
	"context"
	"errors"
	"testing"
	"time"
)

func TestPoolBudgetAdmissionAndRelease(t *testing.T) {
	budget, err := NewBudget(BudgetConfig{Limits: BudgetLimits{CacheBytes: 100}})
	if err != nil {
		t.Fatal(err)
	}
	pool, err := NewPool(PoolConfig{Budget: budget})
	if err != nil {
		t.Fatal(err)
	}
	defer pool.Close()

	first, err := pool.Allocate(context.Background(), 60)
	if err != nil {
		t.Fatalf("Allocate pertama: %v", err)
	}
	if got := budget.Stats().Usage.CacheBytes; got != 60 {
		t.Fatalf("budget cache usage=%d want 60", got)
	}
	if _, err := pool.Allocate(context.Background(), 60); !errors.Is(err, ErrMemoryLimit) {
		t.Fatalf("Allocate kedua err=%v want ErrMemoryLimit", err)
	}
	if budget.Stats().Usage.CacheBytes != 60 {
		t.Fatalf("usage setelah penolakan=%d want tetap 60", budget.Stats().Usage.CacheBytes)
	}
	if err := first.Release(); err != nil {
		t.Fatal(err)
	}
	if got := budget.Stats().Usage.CacheBytes; got != 0 {
		t.Fatalf("usage setelah Release=%d want 0", got)
	}
	// Reuse buffer yang sama wajib mereservasi ulang.
	reused, err := pool.Allocate(context.Background(), 60)
	if err != nil {
		t.Fatalf("Allocate reuse: %v", err)
	}
	if budget.Stats().Usage.CacheBytes != 60 {
		t.Fatalf("usage setelah reuse=%d want 60", budget.Stats().Usage.CacheBytes)
	}
	if err := reused.Release(); err != nil {
		t.Fatal(err)
	}
	if stats := pool.Stats(); stats.Budget == nil || stats.Budget.Usage.CacheBytes != 0 {
		t.Fatalf("pool stats budget=%+v want usage 0", stats.Budget)
	}
}

func TestPoolBudgetQueueDoesNotDeadlock(t *testing.T) {
	// Reservasi budget terjadi sebelum pool.mu diambil, sehingga pemanggil
	// yang mengantre pada policy queue tidak menghalangi Release pemegang
	// reservasi pertama (yang membutuhkan pool.mu via pool.release).
	budget, err := NewBudget(BudgetConfig{Limits: BudgetLimits{CacheBytes: 10}, Policy: PressureQueue})
	if err != nil {
		t.Fatal(err)
	}
	pool, err := NewPool(PoolConfig{Budget: budget})
	if err != nil {
		t.Fatal(err)
	}
	defer pool.Close()
	first, err := pool.Allocate(context.Background(), 10)
	if err != nil {
		t.Fatal(err)
	}
	done := make(chan error, 1)
	go func() {
		second, err := pool.Allocate(context.Background(), 10)
		if err == nil {
			_ = second.Release()
		}
		done <- err
	}()
	deadline := time.Now().Add(2 * time.Second)
	for budget.Stats().Waiting == 0 && time.Now().Before(deadline) {
		time.Sleep(5 * time.Millisecond)
	}
	if budget.Stats().Waiting == 0 {
		t.Fatal("Allocate kedua tidak memasuki antrean budget")
	}
	if err := first.Release(); err != nil {
		t.Fatal(err)
	}
	select {
	case err := <-done:
		if err != nil {
			t.Fatalf("Allocate antrean: %v", err)
		}
	case <-time.After(2 * time.Second):
		t.Fatal("Allocate antrean macet (deadlock dengan pool.mu)")
	}
}

func TestArenaWithBudgetReservesCapacity(t *testing.T) {
	budget, err := NewBudget(BudgetConfig{Limits: BudgetLimits{HeapBytes: 100}})
	if err != nil {
		t.Fatal(err)
	}
	arena, err := NewArenaWithOptions(100, ArenaOptions{Budget: budget})
	if err != nil {
		t.Fatalf("NewArenaWithOptions: %v", err)
	}
	if got := budget.Stats().Usage.HeapBytes; got != 100 {
		t.Fatalf("heap usage=%d want 100 (kapasitas penuh)", got)
	}
	if _, err := NewArenaWithOptions(1, ArenaOptions{Budget: budget}); !errors.Is(err, ErrMemoryLimit) {
		t.Fatalf("arena kedua err=%v want ErrMemoryLimit", err)
	}
	storageHandle, err := arena.Allocate(context.Background(), 40)
	if err != nil {
		t.Fatal(err)
	}
	if err := storageHandle.Release(); err != nil {
		t.Fatal(err)
	}
	if err := arena.Close(); err != nil {
		t.Fatal(err)
	}
	if got := budget.Stats().Usage.HeapBytes; got != 0 {
		t.Fatalf("heap usage setelah Close=%d want 0", got)
	}

	queueBudget, _ := NewBudget(BudgetConfig{Limits: BudgetLimits{HeapBytes: 100}, Policy: PressureQueue})
	if _, err := NewArenaWithOptions(10, ArenaOptions{Budget: queueBudget}); err == nil {
		t.Fatal("arena dengan budget queue harus ditolak di konstruksi")
	}
}

func TestWorkspaceBudgetWiring(t *testing.T) {
	budget, err := NewBudget(BudgetConfig{Limits: BudgetLimits{WorkspaceBytes: 100}})
	if err != nil {
		t.Fatal(err)
	}
	workspace, err := NewWorkspaceWithConfig(WorkspaceConfig{Budget: budget})
	if err != nil {
		t.Fatal(err)
	}
	if _, err := workspace.Add("a", 60); err != nil {
		t.Fatalf("Add a: %v", err)
	}
	if got := budget.Stats().Usage.WorkspaceBytes; got != 100-40 {
		t.Fatalf("workspace usage=%d want 60", got)
	}
	if _, err := workspace.Add("b", 60); !errors.Is(err, ErrMemoryLimit) {
		t.Fatalf("Add b err=%v want ErrMemoryLimit", err)
	}
	// Penolakan tidak boleh membocorkan reservasi: nama b masih bebas dan
	// Add yang lebih kecil berhasil tepat di sisa anggaran.
	if _, err := workspace.Add("b", 40); err != nil {
		t.Fatalf("Add b 40: %v", err)
	}
	if got := budget.Stats().Usage.WorkspaceBytes; got != 100 {
		t.Fatalf("workspace usage=%d want 100", got)
	}
	if err := workspace.Close(); err != nil {
		t.Fatalf("Workspace Close: %v", err)
	}
	if got := budget.Stats().Usage.WorkspaceBytes; got != 0 {
		t.Fatalf("workspace usage setelah Close=%d want 0", got)
	}
}
