package generation

import (
	"context"
	"testing"

	"github.com/adhitiad/gotorch/src/tensor"
)

func mustTensor(t *testing.T, values []float32, dims ...int64) *tensor.Tensor {
	t.Helper()
	out, err := tensor.From(values, dims...)
	if err != nil {
		t.Fatalf("tensor.From: %v", err)
	}
	return out
}

func makeTestCache(t *testing.T, ids []int64) *KVCache {
	t.Helper()
	cache := NewKVCache(1)
	for i, id := range ids {
		key := mustTensor(t, []float32{float32(id)}, 1, 1, 1)
		val := mustTensor(t, []float32{float32(id * 10)}, 1, 1, 1)
		if err := cache.Append(0, key, val); err != nil {
			_ = key.Close()
			_ = val.Close()
			t.Fatalf("append %d: %v", i, err)
		}
	}
	return cache
}

func readFirst(t *testing.T, tt *tensor.Tensor) float32 {
	t.Helper()
	vals, err := tensor.Read[float32](tt)
	if err != nil {
		t.Fatalf("Read: %v", err)
	}
	if len(vals) == 0 {
		t.Fatal("empty tensor")
	}
	return vals[0]
}

func TestPrefixCachePutGetIsolation(t *testing.T) {
	pc := NewPrefixCache(PrefixCacheConfig{MaxEntries: 2, MaxTokens: 16})
	defer pc.Close()

	prefix := []int64{1, 2, 3}
	src := makeTestCache(t, prefix)
	if err := pc.Put(prefix, src); err != nil {
		t.Fatalf("Put: %v", err)
	}

	got, ok := pc.Get(prefix)
	if !ok || got == nil {
		t.Fatal("expected cache hit")
	}
	if got.Len() != 3 {
		t.Fatalf("len = %d", got.Len())
	}
	if v := readFirst(t, got.Get(0).Key); v != 1 {
		t.Fatalf("key[0] = %v", v)
	}

	// Mutate/close returned cache; stored copy must remain intact.
	_ = got.Close()
	got2, ok := pc.Get(prefix)
	if !ok || got2 == nil {
		t.Fatal("expected second hit")
	}
	if got2.Len() != 3 {
		t.Fatalf("len after close = %d", got2.Len())
	}
	_ = got2.Close()

	// Closing source after Put must not break stored copy.
	_ = src.Close()
	got3, ok := pc.Get(prefix)
	if !ok || got3 == nil {
		t.Fatal("expected hit after source close")
	}
	if got3.Len() != 3 {
		t.Fatalf("len after source close = %d", got3.Len())
	}
	_ = got3.Close()
}

func TestPrefixCacheExactMatchAndBounds(t *testing.T) {
	pc := NewPrefixCache(PrefixCacheConfig{MaxEntries: 1, MaxTokens: 8})
	defer pc.Close()

	a := []int64{1, 2}
	b := []int64{1, 2, 3}
	ca := makeTestCache(t, a)
	cb := makeTestCache(t, b)
	defer ca.Close()
	defer cb.Close()

	if err := pc.Put(a, ca); err != nil {
		t.Fatal(err)
	}
	if _, ok := pc.Get([]int64{1, 2, 99}); ok {
		t.Fatal("different prefix must miss")
	}
	// MaxEntries=1 evicts a.
	if err := pc.Put(b, cb); err != nil {
		t.Fatal(err)
	}
	if _, ok := pc.Get(a); ok {
		t.Fatal("evicted prefix should miss")
	}
	if got, ok := pc.Get(b); !ok {
		t.Fatal("expected b hit")
	} else {
		_ = got.Close()
	}
}

func TestPrefixCacheRejectsOffsetAndBadLength(t *testing.T) {
	pc := NewPrefixCache(PrefixCacheConfig{MaxEntries: 2, MaxTokens: 8})
	defer pc.Close()

	cache := makeTestCache(t, []int64{1, 2, 3})
	defer cache.Close()
	if err := cache.EvictOldest(1); err != nil {
		t.Fatal(err)
	}
	if err := pc.Put([]int64{2, 3}, cache); err == nil {
		t.Fatal("offset cache must be rejected")
	}

	cache2 := makeTestCache(t, []int64{1, 2})
	defer cache2.Close()
	if err := pc.Put([]int64{1}, cache2); err == nil {
		t.Fatal("length mismatch must be rejected")
	}
}

func TestPrefixCacheTokenBudget(t *testing.T) {
	pc := NewPrefixCache(PrefixCacheConfig{MaxEntries: 10, MaxTokens: 3})
	defer pc.Close()
	cache := makeTestCache(t, []int64{1, 2, 3, 4})
	defer cache.Close()
	if err := pc.Put([]int64{1, 2, 3, 4}, cache); err == nil {
		t.Fatal("over token budget must be rejected")
	}
}

func TestPrefixCacheCanSeedGeneratorForward(t *testing.T) {
	// Primitive integration check: a cached KV can be used as a starting point
	// by a forward function that respects cached state.
	pc := NewPrefixCache(PrefixCacheConfig{MaxEntries: 2, MaxTokens: 16})
	defer pc.Close()
	prefix := []int64{5, 6}
	prefixCache := makeTestCache(t, prefix)
	if err := pc.Put(prefix, prefixCache); err != nil {
		t.Fatal(err)
	}
	_ = prefixCache.Close()

	seeded, ok := pc.Get(prefix)
	if !ok {
		t.Fatal("miss")
	}
	defer seeded.Close()
	// Ensure the cached state is independent and usable.
	if seeded.Len() != 2 {
		t.Fatalf("seeded len=%d", seeded.Len())
	}
	// Sanity: Generator still works with normal path (no auto-wiring).
	positions := []int64{}
	gen := NewGenerator(cacheTestForward(t, 3, 0, &positions), SamplingConfig{Temperature: 0, RepetitionPenalty: 1, Seed: 1})
	_, err := gen.Generate(context.Background(), []int64{1}, StopOnMaxTokens(1))
	if err != nil {
		t.Fatal(err)
	}
}
func TestGeneratorPrefixCacheReuse(t *testing.T) {
	prefixCache := NewPrefixCache(PrefixCacheConfig{MaxEntries: 4, MaxTokens: 64})
	defer prefixCache.Close()

	seen := [][]int64{}
	forward := func(ctx context.Context, inputIDs []int64, cache *KVCache) (*tensor.Tensor, *KVCache, error) {
		if err := ctx.Err(); err != nil {
			return nil, nil, err
		}
		if cache == nil || cache.Layers() == 0 {
			cache = NewKVCache(1)
		}
		ids := append([]int64(nil), inputIDs...)
		seen = append(seen, ids)
		// Fill cache to represent processed tokens.
		for _, id := range inputIDs {
			key := mustTensor(t, []float32{float32(id)}, 1, 1, 1)
			val := mustTensor(t, []float32{float32(id)}, 1, 1, 1)
			if err := cache.Append(0, key, val); err != nil {
				_ = key.Close()
				_ = val.Close()
				return nil, nil, err
			}
		}
		logits := mustTensor(t, []float32{-1, 1, -1}, 1, 1, 3)
		return logits, cache, nil
	}

	gen := NewGenerator(forward, SamplingConfig{Temperature: 0, RepetitionPenalty: 1, Seed: 1})
	gen.PrefixCache = prefixCache
	_, err := gen.Generate(context.Background(), []int64{9, 8, 7}, StopOnMaxTokens(1))
	if err != nil {
		t.Fatalf("first generate: %v", err)
	}
	seen = nil
	_, err = gen.Generate(context.Background(), []int64{9, 8, 7, 5}, StopOnMaxTokens(1))
	if err != nil {
		t.Fatalf("second generate: %v", err)
	}
	// Expect only suffix [5] and generated token [1] to be forwarded, not full prompt.
	if len(seen) == 0 {
		t.Fatal("no forward calls")
	}
	if len(seen[0]) != 1 || seen[0][0] != 5 {
		t.Fatalf("expected cached prefix reuse, first forward input=%v", seen[0])
	}
}
