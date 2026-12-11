package inference

import (
	"context"
	"testing"
)

func TestTensorMaterializationCacheNeverEvictsActiveEntry(t *testing.T) {
	cache, err := NewTensorMaterializationCacheWithConfig(TensorMaterializationCacheConfig{MaxIdleBytes: 32})
	if err != nil {
		t.Fatal(err)
	}
	a := &countingTensorSource{name: "a", shape: []int64{4}} // 16 byte, tetap aktif
	b := &countingTensorSource{name: "b", shape: []int64{8}} // 32 byte
	c := &countingTensorSource{name: "c", shape: []int64{8}} // 32 byte

	mustAcquire := func(src TensorSource) {
		t.Helper()
		if _, err := cache.Acquire(context.Background(), src); err != nil {
			t.Fatalf("Acquire %s: %v", src.Name(), err)
		}
	}
	mustRelease := func(name string) {
		t.Helper()
		if err := cache.Release(name); err != nil {
			t.Fatalf("Release %s: %v", name, err)
		}
	}

	mustAcquire(a) // aktif sepanjang tekanan idle di bawah
	mustAcquire(b)
	mustRelease("b") // idle b = 32 byte (penuh), a aktif tidak disentuh
	if cache.Len() != 2 {
		t.Fatalf("len=%d want 2 (a aktif + b idle)", cache.Len())
	}
	mustAcquire(c)
	mustRelease("c") // idle b+c = 64 > 32 -> evict b (idle terlama), a tetap aktif
	if cache.Len() != 2 || cache.IdleBytes() != 32 {
		t.Fatalf("len=%d idleBytes=%d want 2/32 (a aktif + c idle)", cache.Len(), cache.IdleBytes())
	}

	mustAcquire(a) // bukti a tidak pernah di-evict: masih cache hit
	if a.Calls() != 1 {
		t.Fatalf("materialisasi a=%d want 1 (entry aktif selamat dari eviction)", a.Calls())
	}
	mustRelease("a")
	mustRelease("a") // sekarang idle: evict c yang terlama
	if cache.Len() != 1 || cache.IdleBytes() != 16 {
		t.Fatalf("len=%d idleBytes=%d want 1/16 (hanya a idle)", cache.Len(), cache.IdleBytes())
	}
}
