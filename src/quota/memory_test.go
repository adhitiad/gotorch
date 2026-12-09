package quota_test

import (
	"errors"
	"testing"

	"github.com/adhitiad/gotorch/src/memory"
	"github.com/adhitiad/gotorch/src/quota"
)

func TestReserveMemoryComposesQuotaAndGlobalBudget(t *testing.T) {
	budget, err := memory.NewBudget(memory.BudgetConfig{Limits: memory.BudgetLimits{HeapBytes: 1000}})
	if err != nil {
		t.Fatalf("NewBudget: %v", err)
	}
	m := mustManager(t, quota.Config{Default: quota.Budget{Limits: map[quota.Dimension]quota.DimensionLimit{
		quota.DimensionMemoryBytes: {MaxInFlight: 500},
	}}})
	ctx := ctxTenant(t, "tenant-a")

	r, err := m.ReserveMemory(ctx, budget, memory.MemoryHeap, 300, quota.ReserveOptions{})
	if err != nil {
		t.Fatalf("ReserveMemory: %v", err)
	}
	if r.Bytes() != 300 {
		t.Fatalf("Bytes=%d, ingin 300", r.Bytes())
	}
	if got := m.Usage("tenant-a").Gauge[quota.DimensionMemoryBytes]; got != 300 {
		t.Fatalf("usage kuota harus 300, dapat %d", got)
	}
	if got := budget.Stats().Usage.HeapBytes; got != 300 {
		t.Fatalf("usage memori global harus 300, dapat %d", got)
	}
	r.Release()
	r.Release()
	if got := m.Usage("tenant-a").Gauge[quota.DimensionMemoryBytes]; got != 0 {
		t.Fatalf("usage kuota harus 0 sesudah Release, dapat %d", got)
	}
	if got := budget.Stats().Usage.HeapBytes; got != 0 {
		t.Fatalf("usage memori harus 0 sesudah Release, dapat %d", got)
	}
}

func TestReserveMemoryRollsBackQuotaWhenGlobalBudgetRejects(t *testing.T) {
	budget, err := memory.NewBudget(memory.BudgetConfig{Limits: memory.BudgetLimits{HeapBytes: 1000}})
	if err != nil {
		t.Fatalf("NewBudget: %v", err)
	}
	m := mustManager(t, quota.Config{Default: quota.Budget{Limits: map[quota.Dimension]quota.DimensionLimit{
		quota.DimensionMemoryBytes: {MaxInFlight: 5000},
	}}})
	ctx := ctxTenant(t, "tenant-a")

	_, err = m.ReserveMemory(ctx, budget, memory.MemoryHeap, 2000, quota.ReserveOptions{})
	if !errors.Is(err, memory.ErrMemoryLimit) {
		t.Fatalf("err=%v, ingin ErrMemoryLimit", err)
	}
	if got := m.Usage("tenant-a").Gauge[quota.DimensionMemoryBytes]; got != 0 {
		t.Fatalf("kuota harus digulung penuh saat budget global menolak, gauge=%d", got)
	}
}

func TestReserveMemoryQuotaDeniesBeforeGlobalBudget(t *testing.T) {
	budget, err := memory.NewBudget(memory.BudgetConfig{Limits: memory.BudgetLimits{HeapBytes: 100000}})
	if err != nil {
		t.Fatalf("NewBudget: %v", err)
	}
	m := mustManager(t, quota.Config{Default: quota.Budget{Limits: map[quota.Dimension]quota.DimensionLimit{
		quota.DimensionMemoryBytes: {MaxInFlight: 100},
	}}})
	ctx := ctxTenant(t, "tenant-a")

	before := budget.Stats().Reservations
	_, err = m.ReserveMemory(ctx, budget, memory.MemoryHeap, 200, quota.ReserveOptions{})
	var exceeded *quota.ExceededError
	if !errors.As(err, &exceeded) {
		t.Fatalf("err=%v, ingin *ExceededError kuota", err)
	}
	if after := budget.Stats().Reservations; after != before {
		t.Fatalf("budget global tidak boleh disentuh saat kuota menolak: reservations %d -> %d", before, after)
	}
}
