package generation

import (
	"errors"
	"sync"
	"testing"

	"github.com/adhitiad/gotorch/src/dtype"
	"github.com/adhitiad/gotorch/src/errs"
	"github.com/adhitiad/gotorch/src/memory"
	"github.com/adhitiad/gotorch/src/tensor"
)

func seqValues(start float64, n int) []float64 {
	out := make([]float64, n)
	for i := range out {
		out[i] = start + float64(i)
	}
	return out
}

func mustSeqTensor(t *testing.T, values []float64, trailing int64) *tensor.Tensor {
	t.Helper()
	seq := int64(len(values)) / trailing
	tensorValue, err := writeFlatValues(dtype.Float32, []int64{1, seq, trailing}, values)
	if err != nil {
		t.Fatalf("writeFlatValues: %v", err)
	}
	return tensorValue
}

func flatOf(t *testing.T, value *tensor.Tensor) []float64 {
	t.Helper()
	values, _, _, err := readFlatValues(value)
	if err != nil {
		t.Fatalf("readFlatValues: %v", err)
	}
	return values
}

func newBlockTestCache(t *testing.T, alloc *KVBlockAllocator, layers int) *KVCache {
	t.Helper()
	cache, err := NewKVCacheWithBlockAllocator(layers, CachePolicy{}, alloc)
	if err != nil {
		t.Fatalf("NewKVCacheWithBlockAllocator: %v", err)
	}
	t.Cleanup(func() { _ = cache.Close() })
	return cache
}

func TestBlockKVCacheAppendAndGetMatchesConcat(t *testing.T) {
	alloc := NewKVBlockAllocator(KVBlockConfig{BlockTokens: 4, MaxBlocks: 128}, nil)
	defer alloc.Close()
	cache := newBlockTestCache(t, alloc, 1)

	chunks := [][]float64{
		seqValues(0, 6),    // seq 3
		seqValues(100, 2),  // seq 1 (melengkapi blok pertama)
		seqValues(200, 8),  // seq 4 (blok penuh kedua)
		seqValues(300, 14), // seq 7 (blok penuh + ekor parsial)
	}
	var want []float64
	for _, chunk := range chunks {
		key := mustSeqTensor(t, chunk, 2)
		value := mustSeqTensor(t, seqValues(1000+float64(len(want)), len(chunk)), 2)
		if err := cache.Append(0, key, value); err != nil {
			t.Fatalf("Append: %v", err)
		}
		want = append(want, chunk...)
	}
	if n, err := cache.LenAt(0); err != nil || n != 15 {
		t.Fatalf("LenAt = %d, %v; want 15", n, err)
	}
	entry := cache.Get(0)
	if entry == nil {
		t.Fatal("Get returned nil for populated block cache")
	}
	defer entry.Key.Close()
	defer entry.Value.Close()
	got := flatOf(t, entry.Key)
	if len(got) != len(want) {
		t.Fatalf("materialized key length %d, want %d", len(got), len(want))
	}
	for i := range want {
		if got[i] != want[i] {
			t.Fatalf("materialized key[%d] = %g, want %g", i, got[i], want[i])
		}
	}
}

func TestBlockKVCacheTrySetTransactionalFailure(t *testing.T) {
	// MaxBlocks=2 tidak cukup untuk key+value seq 8 dengan BlockTokens=4
	// (2 blok key + 2 blok value). TrySet harus gagal tanpa memasang apa pun.
	alloc := NewKVBlockAllocator(KVBlockConfig{BlockTokens: 4, MaxBlocks: 2}, nil)
	defer alloc.Close()
	cache := newBlockTestCache(t, alloc, 1)

	key := mustSeqTensor(t, seqValues(0, 16), 2)
	value := mustSeqTensor(t, seqValues(100, 16), 2)
	err := cache.TrySet(0, key, value)
	if err == nil {
		t.Fatal("TrySet beyond MaxBlocks must fail")
	}
	// Kepemilikan sumber tetap di pemanggil pada error.
	_ = key.Close()
	_ = value.Close()
	if n, lerr := cache.LenAt(0); lerr != nil || n != 0 {
		t.Fatalf("LenAt after failed TrySet = %d, %v; want 0", n, lerr)
	}
	if cache.Get(0) != nil {
		t.Fatal("Get after failed TrySet must be nil (no partial install)")
	}
	if leased, _, _ := alloc.TensorBlockStats(); leased != 0 {
		t.Fatalf("leased after failed TrySet = %d, want 0 (no leak)", leased)
	}
}

func TestBlockKVCachePrefixCloneSharingTailCOW(t *testing.T) {
	alloc := NewKVBlockAllocator(KVBlockConfig{BlockTokens: 4, MaxBlocks: 128}, nil)
	defer alloc.Close()
	cache := newBlockTestCache(t, alloc, 1)

	first := seqValues(0, 6) // seq 3, ekor parsial
	key := mustSeqTensor(t, first, 2)
	value := mustSeqTensor(t, seqValues(100, 6), 2)
	if err := cache.Append(0, key, value); err != nil {
		t.Fatalf("Append first: %v", err)
	}
	prefixCache := NewPrefixCache(PrefixCacheConfig{MaxEntries: 4})
	defer prefixCache.Close()
	if err := prefixCache.Put([]int64{10, 20, 30}, cache); err != nil {
		t.Fatalf("PrefixCache.Put: %v", err)
	}

	// Append berikutnya menulis ulang blok ekor pada cache asal; snapshot
	// clone tidak boleh berubah.
	second := seqValues(200, 4) // seq 2, melengkapi blok ekor lama
	key2 := mustSeqTensor(t, second, 2)
	value2 := mustSeqTensor(t, seqValues(300, 4), 2)
	if err := cache.Append(0, key2, value2); err != nil {
		t.Fatalf("Append second: %v", err)
	}

	clone, n, ok := prefixCache.GetLongest([]int64{10, 20, 30, 40})
	if !ok || n != 3 {
		t.Fatalf("GetLongest ok=%v n=%d, want hit n=3", ok, n)
	}
	defer clone.Close()
	entry := clone.Get(0)
	if entry == nil {
		t.Fatal("clone layer 0 empty")
	}
	defer entry.Key.Close()
	defer entry.Value.Close()
	got := flatOf(t, entry.Key)
	if len(got) != len(first) {
		t.Fatalf("clone key length %d, want %d (snapshot before second append)", len(got), len(first))
	}
	for i := range first {
		if got[i] != first[i] {
			t.Fatalf("clone key[%d] = %g, want %g (tail COW broken)", i, got[i], first[i])
		}
	}
}

func TestBlockKVCacheEvictOldest(t *testing.T) {
	alloc := NewKVBlockAllocator(KVBlockConfig{BlockTokens: 4, MaxBlocks: 128}, nil)
	defer alloc.Close()
	cache := newBlockTestCache(t, alloc, 1)

	source := seqValues(0, 20) // seq 10, trailing 2
	key := mustSeqTensor(t, source, 2)
	value := mustSeqTensor(t, seqValues(100, 20), 2)
	if err := cache.Append(0, key, value); err != nil {
		t.Fatalf("Append: %v", err)
	}
	if err := cache.EvictOldest(5); err != nil {
		t.Fatalf("EvictOldest(5): %v", err)
	}
	if cache.PositionOffset() != 5 {
		t.Fatalf("PositionOffset = %d, want 5", cache.PositionOffset())
	}
	if n, _ := cache.LenAt(0); n != 5 {
		t.Fatalf("LenAt after evict = %d, want 5", n)
	}
	entry := cache.Get(0)
	got := flatOf(t, entry.Key)
	_ = entry.Key.Close()
	_ = entry.Value.Close()
	want := source[10:] // 5 token * trailing 2, dimulai token ke-5
	if len(got) != len(want) {
		t.Fatalf("after evict length %d, want %d values", len(got), len(want))
	}
	for i := range want {
		if got[i] != want[i] {
			t.Fatalf("after evict [%d] = %g, want %g", i, got[i], want[i])
		}
	}
	if err := cache.EvictOldest(5); err != nil {
		t.Fatalf("EvictOldest(rest): %v", err)
	}
	if n, _ := cache.LenAt(0); n != 0 {
		t.Fatalf("LenAt after full evict = %d, want 0", n)
	}
	if cache.Get(0) != nil {
		t.Fatal("Get after full evict must be nil")
	}
}

func TestBlockKVCacheCloseAndCancelReleaseLeases(t *testing.T) {
	alloc := NewKVBlockAllocator(KVBlockConfig{BlockTokens: 4, MaxBlocks: 0}, nil)
	defer alloc.Close()
	cache := newBlockTestCache(t, alloc, 2)
	for layer := 0; layer < 2; layer++ {
		for step := 0; step < 6; step++ {
			key := mustSeqTensor(t, seqValues(float64(layer*100+step), 2), 2)
			value := mustSeqTensor(t, seqValues(500+float64(step), 2), 2)
			if err := cache.Append(layer, key, value); err != nil {
				t.Fatalf("Append layer %d step %d: %v", layer, step, err)
			}
		}
	}
	if err := cache.Close(); err != nil {
		t.Fatalf("Close: %v", err)
	}
	if leased, pooled, _ := alloc.TensorBlockStats(); leased != 0 || pooled != 0 {
		t.Fatalf("stats after close leased=%d pooled=%d, want 0/0 (pooling off)", leased, pooled)
	}
	if used, _ := alloc.Stats(); used != 0 {
		t.Fatalf("allocator used after close = %d, want 0", used)
	}
}

func TestBlockKVCacheBudgetExhaustionTransactional(t *testing.T) {
	// Budget hanya cukup untuk kurang dari satu append besar.
	budget := mustBudget(t, 64)
	alloc := NewKVBlockAllocator(KVBlockConfig{BlockTokens: 4, MaxBlocks: 128}, budget)
	defer alloc.Close()
	cache := newBlockTestCache(t, alloc, 1)

	key := mustSeqTensor(t, seqValues(0, 8), 2) // seq 4
	value := mustSeqTensor(t, seqValues(100, 8), 2)
	if err := cache.Append(0, key, value); err != nil {
		t.Fatalf("small Append within budget: %v", err)
	}
	before := cache.Get(0)
	wantBefore := flatOf(t, before.Key)
	_ = before.Key.Close()
	_ = before.Value.Close()

	bigKey := mustSeqTensor(t, seqValues(200, 40), 2) // seq 20
	bigValue := mustSeqTensor(t, seqValues(300, 40), 2)
	err := cache.Append(0, bigKey, bigValue)
	if !errors.Is(err, memory.ErrMemoryLimit) && !errors.Is(err, errs.ErrResourceExhausted) {
		t.Fatalf("oversized Append: got %v, want budget/resource error", err)
	}
	_ = bigKey.Close()
	_ = bigValue.Close()
	if n, _ := cache.LenAt(0); n != 4 {
		t.Fatalf("LenAt after failed append = %d, want 4 (unchanged)", n)
	}
	after := cache.Get(0)
	gotAfter := flatOf(t, after.Key)
	_ = after.Key.Close()
	_ = after.Value.Close()
	for i := range wantBefore {
		if gotAfter[i] != wantBefore[i] {
			t.Fatalf("content corrupted after failed append [%d] = %g, want %g", i, gotAfter[i], wantBefore[i])
		}
	}
	if leased, _, _ := alloc.TensorBlockStats(); leased != 2 {
		// 1 blok key + 1 blok value dari append pertama yang sukses
		// (seq 4 = satu blok penuh); append gagal tidak menyisakan lease.
		t.Fatalf("leased after failed append = %d, want 2 (only first append)", leased)
	}
}

func TestBlockKVCacheConcurrentCachesSharedAllocator(t *testing.T) {
	alloc := NewKVBlockAllocator(KVBlockConfig{BlockTokens: 4, MaxBlocks: 512}, nil)
	defer alloc.Close()
	caches := make([]*KVCache, 4)
	for i := range caches {
		caches[i] = newBlockTestCache(t, alloc, 1)
	}
	var wg sync.WaitGroup
	writeErrs := make([]error, 4)
	for idx, cache := range caches {
		wg.Add(1)
		go func(idx int, cache *KVCache) {
			defer wg.Done()
			base := float64(idx * 1000)
			for step := 0; step < 20; step++ {
				key, err := writeFlatValues(dtype.Float32, []int64{1, 1, 2}, []float64{base + float64(step*2), base + float64(step*2+1)})
				if err != nil {
					writeErrs[idx] = err
					return
				}
				value, err := writeFlatValues(dtype.Float32, []int64{1, 1, 2}, []float64{base + 500, base + 501})
				if err != nil {
					_ = key.Close()
					writeErrs[idx] = err
					return
				}
				if err := cache.Append(0, key, value); err != nil {
					writeErrs[idx] = err
					return
				}
			}
		}(idx, cache)
	}
	wg.Wait()
	for idx, err := range writeErrs {
		if err != nil {
			t.Fatalf("cache %d append: %v", idx, err)
		}
	}
	for idx, cache := range caches {
		if n, _ := cache.LenAt(0); n != 20 {
			t.Fatalf("cache %d LenAt = %d, want 20", idx, n)
		}
		entry := cache.Get(0)
		got := flatOf(t, entry.Key)
		_ = entry.Key.Close()
		_ = entry.Value.Close()
		base := float64(idx * 1000)
		for tok := 0; tok < 20; tok++ {
			if got[tok*2] != base+float64(tok*2) || got[tok*2+1] != base+float64(tok*2+1) {
				t.Fatalf("cache %d token %d corrupted: got [%g %g]", idx, tok, got[tok*2], got[tok*2+1])
			}
		}
	}
	for _, cache := range caches {
		_ = cache.Close()
	}
	if leased, _, _ := alloc.TensorBlockStats(); leased != 0 {
		t.Fatalf("leased after closing all caches = %d, want 0", leased)
	}
}
