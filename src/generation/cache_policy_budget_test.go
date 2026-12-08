package generation

import (
	"testing"

	"github.com/adhitiad/gotorch/src/dtype"
	"github.com/adhitiad/gotorch/src/memory"
	"github.com/adhitiad/gotorch/src/tensor"
)

// TestCachePolicyBudgetWiresKVCache membuktikan Budget pada CachePolicy
// mengalir lewat NewKVCacheWithPolicy (jalur Generator) dan reservasi
// kategori kv_cache kembali nol setelah cache ditutup.
func TestCachePolicyBudgetWiresKVCache(t *testing.T) {
	budget, err := memory.NewBudget(memory.BudgetConfig{Limits: memory.BudgetLimits{KVCacheBytes: 1024 * 1024}})
	if err != nil {
		t.Fatal(err)
	}
	policy := CachePolicy{Capacity: 16, Budget: budget}
	cache, err := NewKVCacheWithPolicy(2, policy)
	if err != nil {
		t.Fatal(err)
	}
	if cache.BudgetStats() == nil {
		t.Fatal("cache dari policy berbudget harus punya BudgetStats")
	}
	// Tulis satu token ke kedua layer.
	vals := []float32{1, 2, 3, 4}
	kTensor, err := tensor.NewTensor(dtype.Float32, 1, 4)
	if err != nil {
		t.Fatal(err)
	}
	defer kTensor.Close()
	if err := tensor.Write(kTensor, vals); err != nil {
		t.Fatal(err)
	}
	if err := cache.Append(0, kTensor, kTensor); err != nil {
		t.Fatal(err)
	}
	if err := cache.Append(1, kTensor, kTensor); err != nil {
		t.Fatal(err)
	}
	if got := budget.Stats().Usage.KVCacheBytes; got == 0 {
		t.Fatal("resevasi kv_cache harus > 0 setelah append")
	}
	if err := cache.Close(); err != nil {
		t.Fatal(err)
	}
	if got := budget.Stats().Usage.KVCacheBytes; got != 0 {
		t.Fatalf("sesudah close usage=%d want 0", got)
	}
}

// TestCachePolicyBudgetExhaustedRejectsGrowth membuktikan budget kecil
// menolak pertumbuhan cache dengan error, dan jalur Generator yang
// memakai CachePolicy berbudget melepaskan reservasi setelah jalan.
func TestCachePolicyBudgetExhaustedRejectsGrowth(t *testing.T) {
	budget, err := memory.NewBudget(memory.BudgetConfig{Limits: memory.BudgetLimits{KVCacheBytes: 8}})
	if err != nil {
		t.Fatal(err)
	}
	cache, err := NewKVCacheWithPolicy(1, CachePolicy{Capacity: 16, Budget: budget})
	if err != nil {
		t.Fatal(err)
	}
	big, err := tensor.NewTensor(dtype.Float32, 1, 64)
	if err != nil {
		t.Fatal(err)
	}
	defer big.Close()
	if err := cache.Append(0, big, big); err == nil {
		t.Fatal("append melebihi budget harus gagal")
	}
	_ = cache.Close()
	if got := budget.Stats().Usage.KVCacheBytes; got != 0 {
		t.Fatalf("usage sesudah gagal+close=%d want 0", got)
	}
}
