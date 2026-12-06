package generation

import (
	"testing"

	"github.com/adhitiad/gotorch/src/tensor"
)

// Benchmark KV cache T6.8. Append menyalin seluruh urutan setiap langkah
// (concat), jadi biaya per step tumbuh linear terhadap panjang konteks —
// angka di docs mencatat regresi ini sebagai pemicu evaluasi paged cache.

func BenchmarkKVCacheAppendStep(b *testing.B) {
	cache := NewKVCacheWithCapacity(1, 4096)
	defer cache.Close()
	step := make([]float32, 8)
	for i := range step {
		step[i] = float32(i)
	}
	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		if n, err := cache.LenAt(0); err == nil && n >= 4096 {
			cache.Reset()
		}
		key, err := tensor.From(step, int64(1), int64(1), int64(8))
		if err != nil {
			b.Fatal(err)
		}
		value, err := tensor.From(step, int64(1), int64(1), int64(8))
		if err != nil {
			key.Close()
			b.Fatal(err)
		}
		if err := cache.Append(0, key, value); err != nil {
			key.Close()
			value.Close()
			b.Fatal(err)
		}
	}
}

func BenchmarkKVCacheSliceRange(b *testing.B) {
	cache := NewKVCacheWithCapacity(1, 4096)
	defer cache.Close()
	values := make([]float32, 1024*8)
	for i := range values {
		values[i] = float32(i % 13)
	}
	key, err := tensor.From(values, int64(1), int64(1024), int64(8))
	if err != nil {
		b.Fatal(err)
	}
	value, err := tensor.From(values, int64(1), int64(1024), int64(8))
	if err != nil {
		key.Close()
		b.Fatal(err)
	}
	if err := cache.TrySet(0, key, value); err != nil {
		key.Close()
		value.Close()
		b.Fatal(err)
	}
	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		entry, err := cache.SliceRange(0, 0, 1024)
		if err != nil {
			b.Fatal(err)
		}
		entry.Key.Close()
		entry.Value.Close()
	}
}
