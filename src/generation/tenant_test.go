package generation

import "testing"

func provenKey(tenant string) PrefixCacheKey {
	return PrefixCacheKey{
		ModelRevision: "m1", Tokenizer: "tok", PositionConfig: "rope",
		AttentionConfig: "gqa", Tenant: tenant,
	}
}

func TestPrefixCacheKeyRequiresTenant(t *testing.T) {
	key := provenKey("tenant-a")
	key.Tenant = ""
	if key.Proven() {
		t.Fatal("kunci tanpa tenant tidak boleh proven")
	}
	if err := validatePrefixCacheKey(key); err == nil {
		t.Fatal("kunci tanpa tenant harus ditolak validatePrefixCacheKey")
	}
	if !provenKey("tenant-a").Proven() {
		t.Fatal("kunci lengkap dengan tenant harus proven")
	}
	if !(PrefixCacheKey{}).IsZero() {
		t.Fatal("kunci nol harus IsZero")
	}
	if provenKey("tenant-a").IsZero() {
		t.Fatal("kunci terisi tidak boleh IsZero")
	}
}

func TestGeneratorPrefixCacheDispatchIsolatesTenants(t *testing.T) {
	pc := NewPrefixCache(PrefixCacheConfig{MaxEntries: 8, MaxTokens: 128})
	defer pc.Close()
	prompt := []int64{1, 2, 3}
	cache := makeTestCache(t, prompt)
	defer cache.Close()

	genA := &Generator{PrefixCache: pc, PrefixCacheKey: provenKey("tenant-a")}
	genB := &Generator{PrefixCache: pc, PrefixCacheKey: provenKey("tenant-b")}

	genA.prefixCachePut(prompt, cache)
	longer := append(append([]int64(nil), prompt...), 4)
	if _, n, ok := genA.prefixCacheGetLongest(longer); !ok || n != 3 {
		t.Fatalf("generator tenant-a harus hit: n=%d ok=%v", n, ok)
	}
	if _, _, ok := genB.prefixCacheGetLongest(longer); ok {
		t.Fatal("generator tenant-b tidak boleh hit prefix tenant-a")
	}
}

func TestGeneratorPartialKeyNeverFallsBackToLegacyBucket(t *testing.T) {
	pc := NewPrefixCache(PrefixCacheConfig{MaxEntries: 8, MaxTokens: 128})
	defer pc.Close()
	prompt := []int64{1, 2, 3}
	cache := makeTestCache(t, prompt)
	defer cache.Close()

	legacy := &Generator{PrefixCache: pc}
	legacy.prefixCachePut(prompt, cache)
	longer := append(append([]int64(nil), prompt...), 4)
	if _, _, ok := legacy.prefixCacheGetLongest(longer); !ok {
		t.Fatal("mode legacy tanpa kunci harus tetap hit (kompatibilitas lokal)")
	}

	partial := &Generator{PrefixCache: pc, PrefixCacheKey: PrefixCacheKey{Tenant: "tenant-a"}}
	if _, _, ok := partial.prefixCacheGetLongest(longer); ok {
		t.Fatal("kunci parsial tidak boleh jatuh ke bucket legacy bersama")
	}
	before, _ := pc.Stats()
	partial.prefixCachePut(prompt, cache)
	after, _ := pc.Stats()
	if after != before {
		t.Fatalf("put dengan kunci parsial harus dilewati: entries %d -> %d", before, after)
	}
}

func makeCacheWithValue(t *testing.T, ids []int64, value float32) *KVCache {
	t.Helper()
	cache := NewKVCache(1)
	for _, id := range ids {
		key := mustTensor(t, []float32{float32(id)}, 1, 1, 1)
		val := mustTensor(t, []float32{value}, 1, 1, 1)
		if err := cache.Append(0, key, val); err != nil {
			_ = key.Close()
			_ = val.Close()
			t.Fatalf("append: %v", err)
		}
	}
	return cache
}

// TestPrefixCacheSameTokensDifferentTenantContent membuktikan
// prefix token yang sama dengan KV state berbeda per tenant tidak
// pernah tertukar: setiap tenant membaca valuenya sendiri.
func TestPrefixCacheSameTokensDifferentTenantContent(t *testing.T) {
	pc := NewPrefixCache(PrefixCacheConfig{MaxEntries: 2, MaxTokens: 64})
	defer pc.Close()
	prefix := []int64{1, 2, 3}
	cacheA := makeCacheWithValue(t, prefix, 10)
	defer cacheA.Close()
	cacheB := makeCacheWithValue(t, prefix, 999)
	defer cacheB.Close()

	if err := pc.PutWithKey(provenKey("tenant-a"), prefix, cacheA); err != nil {
		t.Fatal(err)
	}
	if err := pc.PutWithKey(provenKey("tenant-b"), prefix, cacheB); err != nil {
		t.Fatal(err)
	}
	gotA, ok := pc.GetWithKey(provenKey("tenant-a"), prefix)
	if !ok {
		t.Fatal("tenant-a harus hit")
	}
	if v := readFirst(t, gotA.Get(0).Value); v != 10 {
		t.Fatalf("tenant-a menerima konten tenant lain: value=%v", v)
	}
	_ = gotA.Close()
	gotB, ok := pc.GetWithKey(provenKey("tenant-b"), prefix)
	if !ok {
		t.Fatal("tenant-b harus hit")
	}
	if v := readFirst(t, gotB.Get(0).Value); v != 999 {
		t.Fatalf("tenant-b menerima konten tenant lain: value=%v", v)
	}
	_ = gotB.Close()
}
