package compiler

import (
	"sync"
	"testing"

	"github.com/adhitiad/gotorch/src/tensor"
)

func cacheTestKey(graphID GraphID) CompileCacheKey {
	return CompileCacheKey{
		GraphID:    graphID,
		IRVersion:  IRVersion,
		NodeCount:  1,
		ValueCount: 2,
		Layout:     tensor.LayoutContiguous,
		MaxWorkers: 1,
	}
}

func cacheTestPlan(graphID GraphID) *ExecutionPlan {
	return &ExecutionPlan{
		graphID: graphID,
		steps: []ExecutionStep{{
			Inputs:  []ValueID{1},
			Outputs: []ValueID{2},
		}},
		maxWorkers: 1,
	}
}

// TestCompileCacheKeySeparatesIRVersions memastikan IRVersion adalah bagian
// identitas cache: bump versi IR tidak boleh memakai ulang plan lama.
func TestCompileCacheKeySeparatesIRVersions(t *testing.T) {
	base := CompileCacheKey{
		GraphID:    1,
		IRVersion:  IRVersion,
		NodeCount:  2,
		ValueCount: 3,
		Layout:     tensor.LayoutContiguous,
		MaxWorkers: 4,
	}
	next := base
	next.IRVersion = IRVersion + 1
	if base.CompileCacheKeyString() == next.CompileCacheKeyString() {
		t.Fatal("cache key must differ when IRVersion changes")
	}

	cache := NewUnboundedCompileCache()
	first := &ExecutionPlan{graphID: base.GraphID, maxWorkers: base.MaxWorkers}
	second := &ExecutionPlan{graphID: next.GraphID, maxWorkers: next.MaxWorkers}
	if !cache.Put(base, first) {
		t.Fatal("Put(base) returned false")
	}
	if got := cache.Get(next); got != nil {
		t.Fatal("cache returned an entry for a different IR version")
	}
	if !cache.Put(next, second) {
		t.Fatal("Put(next) returned false")
	}
	if got := cache.Get(base); got != first {
		t.Fatal("base IR version entry was not preserved")
	}
	if got := cache.Get(next); got != second {
		t.Fatal("next IR version entry was not preserved")
	}
}

// TestNewCompileCacheNonPositiveUsesDocumentedDefaults memastikan 0/negatif
// tidak lagi berarti retensi tak terbatas (migrasi T49.13 D4).
func TestNewCompileCacheNonPositiveUsesDocumentedDefaults(t *testing.T) {
	for _, limit := range []int64{0, -5} {
		cache := NewCompileCache(limit)
		stats := cache.Stats()
		if stats.MaxBytes != DefaultCompileCacheMaxBytes || stats.MaxEntries != DefaultCompileCacheMaxEntries {
			t.Fatalf("NewCompileCache(%d) limits = %d bytes/%d entries, want %d/%d",
				limit, stats.MaxBytes, stats.MaxEntries, DefaultCompileCacheMaxBytes, DefaultCompileCacheMaxEntries)
		}
	}
}

func TestCompileCacheUnboundedExplicitRetainsAll(t *testing.T) {
	cache := NewUnboundedCompileCache()
	for id := GraphID(1); id <= 3; id++ {
		if !cache.Put(cacheTestKey(id), cacheTestPlan(id)) {
			t.Fatalf("Put(graph %d) returned false", id)
		}
	}
	if cache.Len() != 3 {
		t.Fatalf("cache Len = %d, want 3 with unlimited maxBytes", cache.Len())
	}
	for id := GraphID(1); id <= 3; id++ {
		if got := cache.Get(cacheTestKey(id)); got == nil {
			t.Fatalf("graph %d entry was evicted", id)
		}
	}
}

func TestCompileCacheReplaceDoesNotDoubleCount(t *testing.T) {
	cache := NewCompileCache(1024)
	key := cacheTestKey(1)
	first := cacheTestPlan(1)
	second := cacheTestPlan(1)
	if !cache.Put(key, first) {
		t.Fatal("Put(first) returned false")
	}
	const planBytes = int64(16) // one step: (1 input + 1 output) * 8
	if cache.currentBytes != planBytes {
		t.Fatalf("currentBytes = %d, want %d", cache.currentBytes, planBytes)
	}
	if !cache.Put(key, second) {
		t.Fatal("Put(second) returned false")
	}
	if cache.currentBytes != planBytes {
		t.Fatalf("currentBytes after replace = %d, want %d", cache.currentBytes, planBytes)
	}
	if cache.Len() != 1 {
		t.Fatalf("cache Len = %d, want 1", cache.Len())
	}
	if got := cache.Get(key); got != second {
		t.Fatal("replacement plan was not stored")
	}
}

func TestCompileCacheEvictsSizedEntries(t *testing.T) {
	cache := NewCompileCache(16)
	if !cache.Put(cacheTestKey(1), cacheTestPlan(1)) {
		t.Fatal("Put(graph 1) returned false")
	}
	if !cache.Put(cacheTestKey(2), cacheTestPlan(2)) {
		t.Fatal("Put(graph 2) returned false")
	}
	if cache.Len() != 1 {
		t.Fatalf("cache Len = %d, want 1 after eviction", cache.Len())
	}
	if cache.Get(cacheTestKey(1)) != nil {
		t.Fatal("old entry was not evicted")
	}
	if cache.Get(cacheTestKey(2)) == nil {
		t.Fatal("new entry was not stored")
	}
	if cache.currentBytes != 16 {
		t.Fatalf("currentBytes = %d, want 16", cache.currentBytes)
	}
}

func TestCompileCacheConcurrentPutGetInvalidate(t *testing.T) {
	cache := NewUnboundedCompileCache()
	const workers = 8
	const iterations = 100
	var wg sync.WaitGroup
	for worker := 0; worker < workers; worker++ {
		wg.Add(1)
		go func(worker int) {
			defer wg.Done()
			for i := 0; i < iterations; i++ {
				id := GraphID((worker*iterations+i)%16 + 1)
				key := cacheTestKey(id)
				cache.Put(key, cacheTestPlan(id))
				if got := cache.Get(key); got != nil && got.graphID != id {
					t.Errorf("graph %d got plan for graph %d", id, got.graphID)
				}
				if i%7 == 0 {
					cache.Invalidate(key)
				}
			}
		}(worker)
	}
	wg.Wait()
	if cache.Len() > 16 {
		t.Fatalf("cache Len = %d, want at most 16", cache.Len())
	}
}
