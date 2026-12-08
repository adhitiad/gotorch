package generation

import (
	"errors"
	"testing"

	"github.com/adhitiad/gotorch/src/dtype"
	"github.com/adhitiad/gotorch/src/errs"
	"github.com/adhitiad/gotorch/src/memory"
	"github.com/adhitiad/gotorch/src/tensor"
)

func kvPairForBudget(t *testing.T, seqLen int64) (key, value *tensor.Tensor) {
	t.Helper()
	values := make([]float64, seqLen*2)
	key, err := writeFlatValues(dtype.Float32, []int64{1, seqLen, 2}, values)
	if err != nil {
		t.Fatal(err)
	}
	value, err = writeFlatValues(dtype.Float32, []int64{1, seqLen, 2}, values)
	if err != nil {
		_ = key.Close()
		t.Fatal(err)
	}
	return key, value
}

// Entry seq=4 berukuran 2 tensor * (4*2 elemen * 4 byte) = 64 byte.
func TestKVCacheBudgetReserveShrinkRelease(t *testing.T) {
	budget, err := memory.NewBudget(memory.BudgetConfig{Limits: memory.BudgetLimits{KVCacheBytes: 64}})
	if err != nil {
		t.Fatal(err)
	}
	cache, err := NewKVCacheWithBudget(2, CachePolicy{}, budget)
	if err != nil {
		t.Fatalf("NewKVCacheWithBudget: %v", err)
	}

	key, value := kvPairForBudget(t, 4)
	if err := cache.TrySet(0, key, value); err != nil {
		t.Fatalf("TrySet: %v", err)
	}
	if got := budget.Stats().Usage.KVCacheBytes; got != 64 {
		t.Fatalf("kv usage=%d want 64", got)
	}

	// Append seq=1 akan menjadi 80 byte > sisa anggaran 0: ditolak, entry
	// lama utuh, dan kepemilikan tensor baru tetap di pemanggil.
	newKey, newValue := kvPairForBudget(t, 1)
	err = cache.Append(0, newKey, newValue)
	if !errors.Is(err, memory.ErrMemoryLimit) {
		t.Fatalf("Append err=%v want ErrMemoryLimit", err)
	}
	_ = newKey.Close()
	_ = newValue.Close()
	if got, _ := cache.LenAt(0); got != 4 {
		t.Fatalf("seq len=%d want tetap 4 setelah Append gagal", got)
	}
	if got := budget.Stats().Usage.KVCacheBytes; got != 64 {
		t.Fatalf("kv usage setelah gagal=%d want 64", got)
	}

	// Evict 2 token: entry menyusut ke 32 byte, reservasi di-shrink.
	if err := cache.EvictOldest(2); err != nil {
		t.Fatalf("EvictOldest: %v", err)
	}
	if got := budget.Stats().Usage.KVCacheBytes; got != 32 {
		t.Fatalf("kv usage setelah evict=%d want 32", got)
	}
	if got, _ := cache.LenAt(0); got != 2 {
		t.Fatalf("seq len=%d want 2", got)
	}

	cache.Reset()
	if got := budget.Stats().Usage.KVCacheBytes; got != 0 {
		t.Fatalf("kv usage setelah Reset=%d want 0", got)
	}

	key, value = kvPairForBudget(t, 4)
	if err := cache.TrySet(0, key, value); err != nil {
		t.Fatalf("TrySet kedua: %v", err)
	}
	if err := cache.Close(); err != nil {
		t.Fatal(err)
	}
	if got := budget.Stats().Usage.KVCacheBytes; got != 0 {
		t.Fatalf("kv usage setelah Close=%d want 0", got)
	}
}

func TestKVCacheBudgetQueueRejectedAtConstruction(t *testing.T) {
	budget, _ := memory.NewBudget(memory.BudgetConfig{
		Limits: memory.BudgetLimits{KVCacheBytes: 1024},
		Policy: memory.PressureQueue,
	})
	if _, err := NewKVCacheWithBudget(1, CachePolicy{}, budget); !errors.Is(err, errs.ErrInvalidArgument) {
		t.Fatalf("constructor err=%v want ErrInvalidArgument", err)
	}
}
