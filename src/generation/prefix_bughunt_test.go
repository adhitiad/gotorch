package generation

import (
	"testing"

	"github.com/adhitiad/gotorch/src/memory"
)

// TestCloneKVCachePreservesBudgetAccounting mempin bug-hunt D6:
// clone dari cache ber-budget memperoleh reservasi sendiri
// sehingga akuntansi tidak lenyap saat cache sumber ditutup.
func TestCloneKVCachePreservesBudgetAccounting(t *testing.T) {
	budget, err := memory.NewBudget(memory.BudgetConfig{Limits: memory.BudgetLimits{KVCacheBytes: 1024}})
	if err != nil {
		t.Fatal(err)
	}
	src, err := NewKVCacheWithBudget(2, CachePolicy{}, budget)
	if err != nil {
		t.Fatal(err)
	}
	key, value := kvPairForBudget(t, 4) // entry 64 byte
	if err := src.TrySet(0, key, value); err != nil {
		t.Fatal(err)
	}
	if got := budget.Stats().Usage.KVCacheBytes; got != 64 {
		t.Fatalf("usage awal=%d want 64", got)
	}

	clone, err := cloneKVCache(src)
	if err != nil {
		t.Fatal(err)
	}
	if clone.BudgetStats() == nil {
		t.Fatal("clone harus terikat budget yang sama")
	}
	if err := src.Close(); err != nil {
		t.Fatal(err)
	}
	// Setelah sumber ditutup, reservasi clone (64 byte) harus tetap
	// tercatat — bukan nol.
	if got := budget.Stats().Usage.KVCacheBytes; got != 64 {
		t.Fatalf("usage setelah sumber tutup=%d want 64 (reservasi clone)", got)
	}
	if err := clone.Close(); err != nil {
		t.Fatal(err)
	}
	if got := budget.Stats().Usage.KVCacheBytes; got != 0 {
		t.Fatalf("usage setelah clone tutup=%d want 0", got)
	}
}
