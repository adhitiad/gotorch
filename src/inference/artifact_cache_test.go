package inference

import (
	"errors"
	"testing"

	"github.com/adhitiad/gotorch/src/compute"
	"github.com/adhitiad/gotorch/src/errs"
)

func TestArtifactFingerprintDeterministic(t *testing.T) {
	id := ModelIdentity{ModelID: "m", Version: "v1", Revision: "r1"}
	shapes := [][]int64{{1, 4}, {4, 8}}
	a := ArtifactFingerprint(id, shapes, compute.BackendSIMD, "b=2", "a=1")
	b := ArtifactFingerprint(id, shapes, compute.BackendSIMD, "a=1", "b=2")
	if a != b {
		t.Fatalf("fingerprint must be order-independent for extras: %s vs %s", a, b)
	}
	if a == ArtifactFingerprint(id, shapes, compute.BackendBLAS, "a=1", "b=2") {
		t.Fatal("backend kind must change fingerprint")
	}
	if a == ArtifactFingerprint(id, [][]int64{{1, 4}}, compute.BackendSIMD, "a=1", "b=2") {
		t.Fatal("shape must change fingerprint")
	}
	ambiguousA := ModelIdentity{ModelID: `a|version="b"`, Version: "c"}
	ambiguousB := ModelIdentity{ModelID: "a", Version: `b|version="c"`}
	if ArtifactFingerprint(ambiguousA, shapes, compute.BackendSIMD, "a=1", "b=2") ==
		ArtifactFingerprint(ambiguousB, shapes, compute.BackendSIMD, "a=1", "b=2") {
		t.Fatal("identity fields must be unambiguous in fingerprint")
	}
}

func TestArtifactCacheValidation(t *testing.T) {
	if _, err := NewArtifactCache(0); !errors.Is(err, errs.ErrInvalidArgument) {
		t.Fatalf("err = %v, want ErrInvalidArgument", err)
	}
	var nilCache *ArtifactCache
	if _, ok := nilCache.Get("k"); ok {
		t.Fatal("nil cache must miss")
	}
	nilCache.Put("k", 1)
	if got := nilCache.Stats(); got != (ArtifactCacheStats{}) {
		t.Fatalf("nil cache stats = %+v", got)
	}
}

func TestArtifactCacheEviction(t *testing.T) {
	cache, err := NewArtifactCache(2)
	if err != nil {
		t.Fatal(err)
	}
	cache.Put("a", 1)
	cache.Put("b", 2)
	if v, ok := cache.Get("a"); !ok || v.(int) != 1 {
		t.Fatalf("get a = %v, %v", v, ok)
	}
	cache.Put("c", 3)
	if _, ok := cache.Get("a"); ok {
		t.Fatal("oldest entry must be evicted")
	}
	if _, ok := cache.Get("b"); !ok {
		t.Fatal("b must remain")
	}
	cache.Put("b", 20)
	if v, ok := cache.Get("b"); !ok || v.(int) != 20 {
		t.Fatalf("overwrite b = %v, %v", v, ok)
	}
	stats := cache.Stats()
	if stats.Entries != 2 || stats.Evicted != 1 || stats.Puts != 4 {
		t.Fatalf("stats = %+v", stats)
	}
	if stats.Hits != 3 || stats.Misses != 1 {
		t.Fatalf("hits/misses = %d/%d, want 3/1", stats.Hits, stats.Misses)
	}
}
