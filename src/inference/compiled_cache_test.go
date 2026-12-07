package inference

import (
	"testing"

	"github.com/adhitiad/gotorch/src/compiler"
	"github.com/adhitiad/gotorch/src/compute"
)

func TestCompiledGraphCacheByFingerprint(t *testing.T) {
	cache, err := NewCompiledGraphCache(2)
	if err != nil {
		t.Fatalf("NewCompiledGraphCache: %v", err)
	}
	id := ModelIdentity{ModelID: "m", Version: "1", Revision: "r"}
	fpA := ArtifactFingerprint(id, [][]int64{{1, 8}}, compute.BackendReference, "graph=a")
	fpB := ArtifactFingerprint(id, [][]int64{{1, 8}}, compute.BackendReference, "graph=b")
	fpC := ArtifactFingerprint(id, [][]int64{{1, 8}}, compute.BackendReference, "graph=c")
	if fpA == fpB {
		t.Fatal("fingerprints must differ")
	}

	gA := &compiler.CompiledGraph{Fingerprint: "ga"}
	gB := &compiler.CompiledGraph{Fingerprint: "gb"}
	gC := &compiler.CompiledGraph{Fingerprint: "gc"}
	if err := cache.Put(fpA, gA); err != nil {
		t.Fatal(err)
	}
	if err := cache.Put(fpB, gB); err != nil {
		t.Fatal(err)
	}
	if got, ok := cache.Get(fpA); !ok || got.Fingerprint != "ga" {
		t.Fatalf("get A = (%v,%v)", got, ok)
	}
	// Cache eviction is FIFO (insertion order), not LRU.
	if err := cache.Put(fpC, gC); err != nil {
		t.Fatal(err)
	}
	if _, ok := cache.Get(fpA); ok {
		t.Fatal("A should be evicted (FIFO)")
	}
	if got, ok := cache.Get(fpB); !ok || got.Fingerprint != "gb" {
		t.Fatalf("get B = (%v,%v)", got, ok)
	}
	if got, ok := cache.Get(fpC); !ok || got.Fingerprint != "gc" {
		t.Fatalf("get C = (%v,%v)", got, ok)
	}
	stats := cache.Stats()
	if stats.Entries != 2 || stats.Evicted != 1 || stats.Hits < 3 || stats.Misses < 1 {
		t.Fatalf("stats = %+v", stats)
	}
}

func TestCompiledGraphCacheValidation(t *testing.T) {
	cache, err := NewCompiledGraphCache(1)
	if err != nil {
		t.Fatal(err)
	}
	if err := cache.Put("", &compiler.CompiledGraph{}); err == nil {
		t.Fatal("empty fingerprint must fail")
	}
	if err := cache.Put("fp", nil); err == nil {
		t.Fatal("nil graph must fail")
	}
	if _, ok := cache.Get(""); ok {
		t.Fatal("empty key must miss")
	}
	var nilCache *CompiledGraphCache
	if err := nilCache.Put("fp", &compiler.CompiledGraph{}); err == nil {
		t.Fatal("nil cache must fail")
	}
	if _, ok := nilCache.Get("fp"); ok {
		t.Fatal("nil cache must miss")
	}
	if got := nilCache.Stats(); got != (ArtifactCacheStats{}) {
		t.Fatalf("nil stats = %+v", got)
	}
}
