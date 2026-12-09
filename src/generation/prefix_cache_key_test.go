package generation

import "testing"

func TestPrefixCacheSemanticKeyIsolation(t *testing.T) {
	pc := NewPrefixCache(PrefixCacheConfig{MaxEntries: 4, MaxTokens: 64})
	defer pc.Close()
	prefix := []int64{1, 2, 3}
	cache := makeTestCache(t, prefix)
	defer cache.Close()
	keyA := PrefixCacheKey{ModelRevision: "m1", Tokenizer: "tok", PositionConfig: "rope", AttentionConfig: "gqa", Tenant: "a"}
	keyB := PrefixCacheKey{ModelRevision: "m1", Tokenizer: "tok", PositionConfig: "rope", AttentionConfig: "gqa", Tenant: "b"}
	if err := pc.PutWithKey(keyA, prefix, cache); err != nil {
		t.Fatal(err)
	}
	if _, ok := pc.GetWithKey(keyB, prefix); ok {
		t.Fatal("tenant isolation must miss")
	}
	if _, ok := pc.GetWithKey(keyA, prefix); !ok {
		t.Fatal("same key should hit")
	}
}

func TestPrefixCacheRejectsUnprovenKey(t *testing.T) {
	pc := NewPrefixCache(PrefixCacheConfig{MaxEntries: 2, MaxTokens: 16, RequireSemanticKey: true})
	defer pc.Close()
	cache := makeTestCache(t, []int64{1, 2})
	defer cache.Close()
	if err := pc.Put([]int64{1, 2}, cache); err == nil {
		t.Fatal("legacy put must fail when semantic key required")
	}
	if _, ok := pc.Get([]int64{1, 2}); ok {
		t.Fatal("legacy get must miss when semantic key required")
	}
	bad := PrefixCacheKey{ModelRevision: "m1"}
	if err := pc.PutWithKey(bad, []int64{1, 2}, cache); err == nil {
		t.Fatal("unproven key must fail")
	}
	good := PrefixCacheKey{ModelRevision: "m1", Tokenizer: "tok", PositionConfig: "rope", AttentionConfig: "mha", Tenant: "t1"}
	if err := pc.PutWithKey(good, []int64{1, 2}, cache); err != nil {
		t.Fatal(err)
	}
}

func TestPrefixCacheSemanticKeyModelRevisionIsolation(t *testing.T) {
	pc := NewPrefixCache(PrefixCacheConfig{MaxEntries: 4, MaxTokens: 64})
	defer pc.Close()
	prefix := []int64{7, 8}
	cache := makeTestCache(t, prefix)
	defer cache.Close()
	k1 := PrefixCacheKey{ModelRevision: "rev1", Tokenizer: "tok", PositionConfig: "rope", AttentionConfig: "mha", Tenant: "t1"}
	k2 := PrefixCacheKey{ModelRevision: "rev2", Tokenizer: "tok", PositionConfig: "rope", AttentionConfig: "mha", Tenant: "t1"}
	if err := pc.PutWithKey(k1, prefix, cache); err != nil {
		t.Fatal(err)
	}
	if _, ok := pc.GetWithKey(k2, prefix); ok {
		t.Fatal("different model revision must miss")
	}
}
