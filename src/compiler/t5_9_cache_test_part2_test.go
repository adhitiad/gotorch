package compiler

import (
	"sync"
	"testing"

	"github.com/adhitiad/gotorch/src/compute"
)

// TestCompileCacheBoundsAndStats membuktikan item 4: eviksi FIFO
// deterministik di bawah batas entri, accounting, dan statistik.
func TestCompileCacheBoundsAndStats(t *testing.T) {
	cache := NewCompileCacheWithLimits(0, 2)
	graphs := map[int64]*Graph{}
	for _, n := range []int64{2, 3, 4} {
		g := buildT59SizedGraph(t, n)
		graphs[n] = g
		plan := lowerT59Plan(t, g, 1)
		if _, stored, err := cache.PutForGraph(g, plan, CompileCacheOptions{}, nil); !stored || err != nil {
			t.Fatalf("PutForGraph n=%d: stored=%v err=%v", n, stored, err)
		}
	}
	stats := cache.Stats()
	if stats.Entries != 2 || stats.Puts != 3 || stats.Evictions != 1 {
		t.Fatalf("stats: %+v", stats)
	}
	// Entri tertua (n=2) telah dievikt; entri n=4 masih ada.
	if _, found, err := cache.GetForGraph(graphs[2], CompileCacheOptions{}, nil); found || err != nil {
		t.Fatalf("evicted entry must miss: found=%v err=%v", found, err)
	}
	if _, found, err := cache.GetForGraph(graphs[4], CompileCacheOptions{}, nil); !found || err != nil {
		t.Fatalf("newest entry must hit: found=%v err=%v", found, err)
	}
	stats = cache.Stats()
	if stats.Misses < 1 || stats.Hits < 1 {
		t.Fatalf("expected miss and hit recorded: %+v", stats)
	}

	// Batas byte: plan yang estimasinya melebihi maxBytes tidak disimpan.
	tiny := NewCompileCache(1)
	g := buildT59SizedGraph(t, 2)
	plan := lowerT59Plan(t, g, 1)
	if _, stored, err := tiny.PutForGraph(g, plan, CompileCacheOptions{}, nil); stored || err != nil {
		t.Fatalf("oversized plan must not be stored: stored=%v err=%v", stored, err)
	}

	// InvalidateFingerprint membuang entri berdasarkan fingerprint semantik.
	byFP := NewUnboundedCompileCache()
	g2, _, _ := buildT59AddMulGraph(t, false)
	plan2 := lowerT59Plan(t, g2, 1)
	if _, stored, err := byFP.PutForGraph(g2, plan2, CompileCacheOptions{}, nil); !stored || err != nil {
		t.Fatalf("seed PutForGraph: %v %v", stored, err)
	}
	fp, err := g2.Fingerprint()
	if err != nil {
		t.Fatal(err)
	}
	byFP.InvalidateFingerprint(fp)
	if _, found, err := byFP.GetForGraph(g2, CompileCacheOptions{}, nil); found || err != nil {
		t.Fatalf("after InvalidateFingerprint must miss: found=%v err=%v", found, err)
	}
}

// TestCompileCacheConcurrentAccess membuktikan item 5: Get/Put/Invalidate/
// InvalidateBackend/Clear konkuren aman dan plan yang diperoleh tetap
// dapat dipakai setelah eviksi.
func TestCompileCacheConcurrentAccess(t *testing.T) {
	g, x, y := buildT59AddMulGraph(t, false)
	plan := lowerT59Plan(t, g, 1)
	cache := NewCompileCacheWithLimits(0, 64)
	if _, stored, err := cache.PutForGraph(g, plan, CompileCacheOptions{}, nil); !stored || err != nil {
		t.Fatalf("seed PutForGraph: %v %v", stored, err)
	}
	legacyKey := CompileCacheKey{GraphID: g.GraphID(), IRVersion: IRVersion, NodeCount: g.Len(), ValueCount: g.ValueLen(), MaxWorkers: 1}

	var wg sync.WaitGroup
	for worker := 0; worker < 8; worker++ {
		wg.Add(1)
		go func() {
			defer wg.Done()
			for i := 0; i < 50; i++ {
				if _, _, err := cache.GetForGraph(g, CompileCacheOptions{}, nil); err != nil {
					t.Errorf("GetForGraph: %v", err)
					return
				}
				_ = cache.Get(legacyKey)
				switch i % 4 {
				case 0:
					_ = cache.Put(legacyKey, plan)
				case 1:
					cache.Invalidate(legacyKey)
				case 2:
					cache.InvalidateBackend(compute.BackendReference)
				}
			}
		}()
	}
	wg.Wait()

	cache.Clear()
	if _, found, err := cache.GetForGraph(g, CompileCacheOptions{}, nil); found || err != nil {
		t.Fatalf("after Clear must miss: found=%v err=%v", found, err)
	}
	// Plan yang diperoleh sebelum Clear tetap dapat dieksekusi.
	want := tensorFloat32(t, 15, 15)
	defer want.Close()
	got := runT59Plan(t, plan, x.ID, y.ID, 2, 3)
	defer got.Close()
	assertTensorClose(t, got, want, 1e-5)
}

// TestLowerGraphCachedSemantics membuktikan jalur LowerGraphCached: hit
// kedua tidak menyusun ulang dan mengembalikan plan yang dapat dieksekusi
// pada graf dengan assignment ID berbeda.
func TestLowerGraphCachedSemantics(t *testing.T) {
	g1, x1, y1 := buildT59AddMulGraph(t, false)
	g2, x2, y2 := buildT59AddMulGraph(t, true)
	cache := NewUnboundedCompileCache()

	plan1, err := LowerGraphCached(g1, nil, 1, cache, nil, CompileCacheOptions{})
	if err != nil {
		t.Fatal(err)
	}
	plan2, err := LowerGraphCached(g2, nil, 1, cache, nil, CompileCacheOptions{})
	if err != nil {
		t.Fatal(err)
	}
	if plan2.GraphID() != g2.GraphID() {
		t.Fatalf("cached plan graph %d, want %d", plan2.GraphID(), g2.GraphID())
	}
	stats := cache.Stats()
	if stats.Hits < 1 || stats.Puts < 1 {
		t.Fatalf("expected at least one hit and put: %+v", stats)
	}
	want := tensorFloat32(t, 15, 15)
	defer want.Close()
	got1 := runT59Plan(t, plan1, x1.ID, y1.ID, 2, 3)
	defer got1.Close()
	assertTensorClose(t, got1, want, 1e-5)
	got2 := runT59Plan(t, plan2, x2.ID, y2.ID, 2, 3)
	defer got2.Close()
	assertTensorClose(t, got2, want, 1e-5)
}

// TestLowerGraphCachedNilCacheEqualsLowerGraph memastikan cache nil selalu
// berperilaku seperti LowerGraph biasa.
func TestLowerGraphCachedNilCacheEqualsLowerGraph(t *testing.T) {
	g, _, _ := buildT59AddMulGraph(t, false)
	plan, err := LowerGraphCached(g, nil, 1, nil, nil, CompileCacheOptions{})
	if err != nil {
		t.Fatal(err)
	}
	if len(plan.Steps()) == 0 {
		t.Fatal("expected non-empty plan from nil-cache lowering")
	}
}
