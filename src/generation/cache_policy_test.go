package generation

import (
	"context"
	"errors"
	"testing"

	"github.com/adhitiad/gotorch/src/errs"
	"github.com/adhitiad/gotorch/src/tensor"
)

func TestCachePolicyValidate(t *testing.T) {
	valid := []CachePolicy{
		{},
		{Capacity: 8},
		{Capacity: 8, Eviction: CacheEvictionReject},
		{Capacity: 8, Eviction: CacheEvictionOldest},
	}
	for _, policy := range valid {
		if err := policy.Validate(); err != nil {
			t.Fatalf("valid policy %+v rejected: %v", policy, err)
		}
	}
	invalid := []CachePolicy{
		{Capacity: -1},
		{Eviction: "bogus"},
		{Eviction: CacheEvictionOldest},
	}
	for _, policy := range invalid {
		if err := policy.Validate(); err == nil {
			t.Fatalf("invalid policy %+v accepted", policy)
		}
	}
}

func appendCacheTokenAt(cache *KVCache, layer, id, position int64) error {
	key, err := tensor.From([]float32{float32(id), float32(position)}, 1, 1, 2)
	if err != nil {
		return err
	}
	value, err := tensor.From([]float32{float32(id)}, 1, 1, 1)
	if err != nil {
		_ = key.Close()
		return err
	}
	if err := cache.Append(int(layer), key, value); err != nil {
		_ = key.Close()
		_ = value.Close()
		return err
	}
	return nil
}

func TestKVCacheEvictOldest(t *testing.T) {
	cache := NewKVCacheWithCapacity(2, 8)
	for layer := int64(0); layer < 2; layer++ {
		for i := int64(0); i < 4; i++ {
			if err := appendCacheTokenAt(cache, layer, i, i); err != nil {
				t.Fatalf("append layer %d token %d: %v", layer, i, err)
			}
		}
	}
	if got := cache.Len(); got != 4 {
		t.Fatalf("Len = %d, want 4", got)
	}
	if err := cache.EvictOldest(1); err != nil {
		t.Fatalf("EvictOldest: %v", err)
	}
	if got := cache.Len(); got != 3 {
		t.Fatalf("Len after eviction = %d, want 3", got)
	}
	if got := cache.PositionOffset(); got != 1 {
		t.Fatalf("PositionOffset = %d, want 1", got)
	}
	for layer := 0; layer < 2; layer++ {
		key := cache.Get(layer).Key
		values, err := tensor.Read[float32](key)
		if err != nil {
			t.Fatal(err)
		}
		// Token 0 sudah dibuang; nilai pertama sekarang token 1.
		if values[0] != 1 || values[2] != 2 {
			t.Fatalf("layer %d key values after eviction = %v", layer, values)
		}
	}
	if err := cache.EvictOldest(3); err != nil {
		t.Fatalf("EvictOldest all: %v", err)
	}
	if got := cache.Len(); got != 0 {
		t.Fatalf("Len after full eviction = %d, want 0", got)
	}
	if got := cache.PositionOffset(); got != 4 {
		t.Fatalf("PositionOffset after full eviction = %d, want 4", got)
	}
	cache.Reset()
	if got := cache.PositionOffset(); got != 0 {
		t.Fatalf("PositionOffset after Reset = %d, want 0", got)
	}
}

func TestKVCacheEvictOldestAtomic(t *testing.T) {
	cache := NewKVCache(2)
	for i := int64(0); i < 4; i++ {
		if err := appendCacheTokenAt(cache, 0, i, i); err != nil {
			t.Fatal(err)
		}
	}
	// Layer 1 hanya punya dua token; eviction tiga token harus gagal tanpa
	// mengubah layer 0.
	for i := int64(0); i < 2; i++ {
		if err := appendCacheTokenAt(cache, 1, i, i); err != nil {
			t.Fatal(err)
		}
	}
	if err := cache.EvictOldest(3); err == nil {
		t.Fatal("eviction beyond a layer length must fail")
	}
	if got := cache.Len(); got != 4 {
		t.Fatalf("failed eviction mutated cache: Len = %d", got)
	}
	if got := cache.PositionOffset(); got != 0 {
		t.Fatalf("failed eviction changed offset: %d", got)
	}
	if err := cache.EvictOldest(0); err != nil {
		t.Fatalf("zero eviction: %v", err)
	}
	if err := cache.EvictOldest(-1); err == nil {
		t.Fatal("negative eviction must fail")
	}
	var nilCache *KVCache
	if err := nilCache.EvictOldest(1); err == nil {
		t.Fatal("nil cache eviction must fail")
	}
}

func TestKVCachePolicyStored(t *testing.T) {
	cache, err := NewKVCacheWithPolicy(1, CachePolicy{Capacity: 4, Eviction: CacheEvictionOldest})
	if err != nil {
		t.Fatalf("NewKVCacheWithPolicy: %v", err)
	}
	if got := cache.Policy(); got.Capacity != 4 || got.Eviction != CacheEvictionOldest {
		t.Fatalf("Policy = %+v", got)
	}
	if got := cache.Capacity(); got != 4 {
		t.Fatalf("Capacity = %d", got)
	}
	if _, err := NewKVCacheWithPolicy(1, CachePolicy{Eviction: CacheEvictionOldest}); err == nil {
		t.Fatal("evict-oldest without capacity must be rejected")
	}
	plain := NewKVCacheWithCapacity(1, 3)
	if got := plain.Policy(); got.Capacity != 3 || got.Eviction != CacheEvictionReject {
		t.Fatalf("capacity constructor policy = %+v", got)
	}
	var nilCache *KVCache
	if got := nilCache.Policy(); got.Eviction != CacheEvictionReject {
		t.Fatalf("nil cache policy = %+v", got)
	}
}

func TestGeneratorCachePolicyReject(t *testing.T) {
	positions := []int64{}
	gen := NewGenerator(cacheTestForward(t, 3, 4, &positions), SamplingConfig{Temperature: 0, RepetitionPenalty: 1, Seed: 42})
	gen.CachePolicy = CachePolicy{Capacity: 4, Eviction: CacheEvictionReject}
	_, err := gen.Generate(context.Background(), []int64{1, 2, 3}, StopOnMaxTokens(5))
	if err == nil {
		t.Fatal("generation beyond cache capacity must fail")
	}
	if !errors.Is(err, errs.ErrResourceExhausted) {
		t.Fatalf("error = %v, want ErrResourceExhausted", err)
	}
}

func TestGeneratorCachePolicyEvictOldest(t *testing.T) {
	positions := []int64{}
	gen := NewGenerator(cacheTestForward(t, 3, 4, &positions), SamplingConfig{Temperature: 0, RepetitionPenalty: 1, Seed: 42})
	gen.CachePolicy = CachePolicy{Capacity: 4, Eviction: CacheEvictionOldest}
	results, err := gen.Generate(context.Background(), []int64{1, 2, 3}, StopOnMaxTokens(5))
	if err != nil {
		t.Fatalf("Generate: %v", err)
	}
	if len(results) != 5 {
		t.Fatalf("generated = %d, want 5", len(results))
	}
	want := []int64{0, 1, 2, 3, 4, 5, 6}
	if len(positions) != len(want) {
		t.Fatalf("positions = %v, want %v", positions, want)
	}
	for i := range want {
		if positions[i] != want[i] {
			t.Fatalf("positions = %v, want %v", positions, want)
		}
	}
}

// cacheTestForward menambahkan setiap input token ke cache dan memakai
// PositionOffset untuk menghitung posisi absolut. Logits selalu memilih
// token 0.
func cacheTestForward(t *testing.T, vocab, capacity int64, positions *[]int64) func(context.Context, []int64, *KVCache) (*tensor.Tensor, *KVCache, error) {
	t.Helper()
	return func(ctx context.Context, inputIDs []int64, cache *KVCache) (*tensor.Tensor, *KVCache, error) {
		if err := ctx.Err(); err != nil {
			return nil, nil, err
		}
		if cache == nil || cache.Layers() == 0 {
			cache = NewKVCacheWithCapacity(1, capacity)
		}
		for _, id := range inputIDs {
			position := cache.PositionOffset() + int64(cache.Len())
			*positions = append(*positions, position)
			if err := appendCacheTokenAt(cache, 0, id, position); err != nil {
				return nil, nil, err
			}
		}
		values := make([]float32, vocab)
		for i := range values {
			values[i] = -1
		}
		values[0] = 1
		logits, err := tensor.From(values, 1, 1, vocab)
		if err != nil {
			return nil, nil, err
		}
		return logits, cache, nil
	}
}

func TestGeneratorCachePolicyDefaultUnbounded(t *testing.T) {
	positions := []int64{}
	gen := NewGenerator(cacheTestForward(t, 3, 0, &positions), SamplingConfig{Temperature: 0, RepetitionPenalty: 1, Seed: 42})
	if _, err := gen.Generate(context.Background(), []int64{1, 2, 3}, StopOnMaxTokens(16)); err != nil {
		t.Fatalf("unbounded generation: %v", err)
	}
	if len(positions) != 18 {
		t.Fatalf("positions = %d, want 18", len(positions))
	}
}
