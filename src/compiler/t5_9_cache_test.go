package compiler

import (
	"context"
	"fmt"
	"sync"
	"testing"

	"github.com/adhitiad/gotorch/src/compute"
	"github.com/adhitiad/gotorch/src/dtype"
	"github.com/adhitiad/gotorch/src/tensor"
)

// buildT59AddMulGraph membangun (x + y) * y dengan node OpOutput.
// Bila shuffled=true, graf dibangun dengan assignment ID berbeda (nilai tak
// terpakai di depan dan input dibuat dalam urutan terbalik) tetapi urutan
// pemakaian kanonik identik, sehingga fingerprint harus sama.
func buildT59AddMulGraph(t *testing.T, shuffled bool) (*Graph, *Value, *Value) {
	t.Helper()
	g := NewGraph("t59-addmul")
	if shuffled {
		if _, err := g.AddValue(dtype.Float32, []int64{4}); err != nil {
			t.Fatalf("unused AddValue: %v", err)
		}
	}
	var x, y *Value
	var err error
	if shuffled {
		y, err = g.AddValue(dtype.Float32, []int64{2})
		if err != nil {
			t.Fatal(err)
		}
		x, err = g.AddValue(dtype.Float32, []int64{2})
		if err != nil {
			t.Fatal(err)
		}
	} else {
		x, err = g.AddValue(dtype.Float32, []int64{2})
		if err != nil {
			t.Fatal(err)
		}
		y, err = g.AddValue(dtype.Float32, []int64{2})
		if err != nil {
			t.Fatal(err)
		}
	}
	sum, err := g.AddNode(OpAdd, x, y)
	if err != nil {
		t.Fatalf("AddNode add: %v", err)
	}
	prod, err := g.AddNode(OpMul, sum.Outputs[0], y)
	if err != nil {
		t.Fatalf("AddNode mul: %v", err)
	}
	if _, err := g.AddNode(OpOutput, prod.Outputs[0]); err != nil {
		t.Fatalf("AddNode output: %v", err)
	}
	return g, x, y
}

func lowerT59Plan(t *testing.T, g *Graph, workers int) *ExecutionPlan {
	t.Helper()
	plan, err := LowerGraph(g, NewKernelSelector(nil), workers)
	if err != nil {
		t.Fatalf("LowerGraph: %v", err)
	}
	return plan
}

// runT59Plan mengeksekusi plan dengan input x/y float32 [2] dan mengembalikan
// tensor output.
func runT59Plan(t *testing.T, plan *ExecutionPlan, xID, yID ValueID, x, y float32) *tensor.Tensor {
	t.Helper()
	registry, err := compute.NewDefaultCPURegistry()
	if err != nil {
		t.Fatalf("NewDefaultCPURegistry: %v", err)
	}
	defer registry.Close()
	exec, err := NewCPUExecutor(plan, registry)
	if err != nil {
		t.Fatalf("NewCPUExecutor: %v", err)
	}
	tx, err := tensor.From[float32]([]float32{x, x}, 2)
	if err != nil {
		t.Fatal(err)
	}
	defer tx.Close()
	ty, err := tensor.From[float32]([]float32{y, y}, 2)
	if err != nil {
		t.Fatal(err)
	}
	defer ty.Close()
	engine := NewExecutionEngine(plan, exec)
	engine.SetInputValue(xID, tx)
	engine.SetInputValue(yID, ty)
	if err := engine.Run(context.Background(), nil); err != nil {
		t.Fatalf("Run: %v", err)
	}
	var outValueID ValueID
	for _, step := range plan.Steps() {
		if step.Op == OpOutput {
			outValueID = step.Outputs[0]
		}
	}
	outs := engine.Outputs()
	tt, ok := outs[outValueID].(*tensor.Tensor)
	if !ok {
		t.Fatal("no tensor output")
	}
	// Salin nilai sebelum engine/registry ditutup; tensor output dimiliki
	// engine dan tidak boleh dipakai setelah test selesai.
	outVals, err := tensor.Read[float32](tt)
	if err != nil {
		t.Fatal(err)
	}
	want, err := tensor.From[float32](outVals, 2)
	if err != nil {
		t.Fatal(err)
	}
	return want
}

// TestSemanticCacheSharesAcrossShuffledIDs membuktikan item 1: dua graf yang
// identik secara semantik tetapi assignment ID berbeda berbagi satu
// identitas cache, dan plan yang ter-cache ter-remap dengan benar.
func TestSemanticCacheSharesAcrossShuffledIDs(t *testing.T) {
	g1, x1, y1 := buildT59AddMulGraph(t, false)
	g2, x2, y2 := buildT59AddMulGraph(t, true)
	fp1, err := g1.Fingerprint()
	if err != nil {
		t.Fatal(err)
	}
	fp2, err := g2.Fingerprint()
	if err != nil {
		t.Fatal(err)
	}
	if fp1 != fp2 {
		t.Fatalf("fingerprints differ: %q vs %q", fp1, fp2)
	}
	if x1.ID == x2.ID && y1.ID == y2.ID {
		t.Fatalf("shuffled graph must assign different raw IDs: x %d/%d y %d/%d", x1.ID, x2.ID, y1.ID, y2.ID)
	}

	cache := NewCompileCache(0)
	plan1 := lowerT59Plan(t, g1, 1)
	key1, stored, err := cache.PutForGraph(g1, plan1, CompileCacheOptions{}, nil)
	if !stored || err != nil {
		t.Fatalf("PutForGraph: stored=%v err=%v", stored, err)
	}

	plan2, found, err := cache.GetForGraph(g2, CompileCacheOptions{}, nil)
	if !found || err != nil {
		t.Fatalf("GetForGraph shuffled: found=%v err=%v", found, err)
	}
	if plan2.GraphID() != g2.GraphID() {
		t.Fatalf("remapped plan graph %d, want %d", plan2.GraphID(), g2.GraphID())
	}
	if len(plan2.Steps()) != len(plan1.Steps()) {
		t.Fatalf("remapped steps %d, want %d", len(plan2.Steps()), len(plan1.Steps()))
	}

	key2, err := CacheKeyForGraph(g2, nil, CompileCacheOptions{}, nil)
	if err != nil {
		t.Fatal(err)
	}
	if key1.CompileCacheKeyString() != key2.CompileCacheKeyString() {
		t.Fatalf("semantic keys differ:\n%s\n%s", key1.CompileCacheKeyString(), key2.CompileCacheKeyString())
	}

	// Kedua plan dieksekusi: (2 + 3) * 3 = 15.
	want := tensorFloat32(t, 15, 15)
	defer want.Close()
	assertTensorClose(t, runT59Plan(t, plan1, x1.ID, y1.ID, 2, 3), want, 1e-5)
	got2 := runT59Plan(t, plan2, x2.ID, y2.ID, 2, 3)
	defer got2.Close()
	assertTensorClose(t, got2, want, 1e-5)
}

func tensorFloat32(t *testing.T, vals ...float32) *tensor.Tensor {
	t.Helper()
	tt, err := tensor.From[float32](vals, int64(len(vals)))
	if err != nil {
		t.Fatalf("tensor.From: %v", err)
	}
	return tt
}

// TestSemanticCacheKeySeparatesVersions membuktikan item 1/3: perubahan
// compiler/IR/pass/kernel/backend/precision/device/worker/options mengubah
// identitas sehingga plan lama tidak pernah dipakai ulang.
func TestSemanticCacheKeySeparatesVersions(t *testing.T) {
	g, _, _ := buildT59AddMulGraph(t, false)
	plan := lowerT59Plan(t, g, 1)
	base, err := CacheKeyForGraph(g, plan, CompileCacheOptions{}, nil)
	if err != nil {
		t.Fatal(err)
	}
	baseStr := base.CompileCacheKeyString()

	mutations := map[string]func(*CompileCacheKey){
		"compiler version": func(k *CompileCacheKey) { k.CompilerVersion++ },
		"ir version":       func(k *CompileCacheKey) { k.IRVersion++ },
		"pass fingerprint": func(k *CompileCacheKey) { k.PassFingerprint = "changed" },
		"kernel identity": func(k *CompileCacheKey) {
			k.KernelIdentities = append(append([]string(nil), k.KernelIdentities...), "extra@9")
		},
		"backend kinds":    func(k *CompileCacheKey) { k.BackendKinds = []compute.BackendKind{compute.BackendReference} },
		"compile options":  func(k *CompileCacheKey) { k.CompileOptions = append([]string(nil), "opt-in") },
		"precision policy": func(k *CompileCacheKey) { k.PrecisionPolicy = "mixed" },
		"device": func(k *CompileCacheKey) {
			k.Devices = append(append([]string(nil), k.Devices...), "cuda:1")
		},
		"max workers": func(k *CompileCacheKey) { k.MaxWorkers++ },
	}
	for name, mutate := range mutations {
		k := base
		mutate(&k)
		if k.CompileCacheKeyString() == baseStr {
			t.Errorf("%s: key unchanged after mutation", name)
		}
	}

	// Registry dengan kernel terdaftar mengubah komponen identitas kernel.
	reg := compute.NewRegistry()
	if err := reg.Register(compute.NewReferenceCPUBackend()); err != nil {
		t.Fatal(err)
	}
	withReg, err := CacheKeyForGraph(g, plan, CompileCacheOptions{}, reg)
	if err != nil {
		t.Fatal(err)
	}
	if withReg.CompileCacheKeyString() == baseStr {
		t.Fatal("registry kernel identities did not change semantic key")
	}

	// Opsi yang berbeda pada jalur Get menghasilkan miss, bukan reuse.
	cache := NewCompileCache(0)
	if _, stored, err := cache.PutForGraph(g, plan, CompileCacheOptions{}, nil); !stored || err != nil {
		t.Fatalf("PutForGraph: %v %v", stored, err)
	}
	if _, found, err := cache.GetForGraph(g, CompileCacheOptions{MaxWorkers: 4}, nil); found || err != nil {
		t.Fatalf("different MaxWorkers must miss: found=%v err=%v", found, err)
	}
	if _, found, err := cache.GetForGraph(g, CompileCacheOptions{PrecisionPolicy: "mixed"}, nil); found || err != nil {
		t.Fatalf("different precision must miss: found=%v err=%v", found, err)
	}
}

// buildT59ConstantGraph membangun x * k dengan konstanta k.
func buildT59ConstantGraph(t *testing.T, c float64) *Graph {
	t.Helper()
	g := NewGraph("t59-const")
	x, err := g.AddValue(dtype.Float32, []int64{2})
	if err != nil {
		t.Fatal(err)
	}
	k, err := g.AddValue(dtype.Float32, []int64{2})
	if err != nil {
		t.Fatal(err)
	}
	if err := g.SetConstantValue(k.ID, []float64{c, c}); err != nil {
		t.Fatalf("SetConstantValue: %v", err)
	}
	mul, err := g.AddNode(OpMul, x, k)
	if err != nil {
		t.Fatalf("AddNode mul: %v", err)
	}
	if _, err := g.AddNode(OpOutput, mul.Outputs[0]); err != nil {
		t.Fatalf("AddNode output: %v", err)
	}
	return g
}

// TestSemanticCacheExcludesDynamicData membuktikan item 2: payload konstanta
// (dan data input dinamis) tidak masuk identitas kecuali diminta eksplisit
// lewat IncludeConstants.
func TestSemanticCacheExcludesDynamicData(t *testing.T) {
	g1 := buildT59ConstantGraph(t, 2)
	g2 := buildT59ConstantGraph(t, 5)
	plan1 := lowerT59Plan(t, g1, 1)

	key1, err := CacheKeyForGraph(g1, plan1, CompileCacheOptions{}, nil)
	if err != nil {
		t.Fatal(err)
	}
	key2, err := CacheKeyForGraph(g2, nil, CompileCacheOptions{}, nil)
	if err != nil {
		t.Fatal(err)
	}
	if key1.Fingerprint != key2.Fingerprint {
		t.Fatal("fingerprints differ for structurally equal graphs")
	}
	if key1.CompileCacheKeyString() != key2.CompileCacheKeyString() {
		t.Fatalf("default keys must match across different constant payloads:\n%s\n%s",
			key1.CompileCacheKeyString(), key2.CompileCacheKeyString())
	}
	if key1.ConstantDigest != "" || key2.ConstantDigest != "" {
		t.Fatalf("constant digest must be empty by default: %q %q", key1.ConstantDigest, key2.ConstantDigest)
	}

	keyC1, err := CacheKeyForGraph(g1, plan1, CompileCacheOptions{IncludeConstants: true}, nil)
	if err != nil {
		t.Fatal(err)
	}
	keyC2, err := CacheKeyForGraph(g2, nil, CompileCacheOptions{IncludeConstants: true}, nil)
	if err != nil {
		t.Fatal(err)
	}
	if keyC1.ConstantDigest == "" || keyC1.ConstantDigest == keyC2.ConstantDigest {
		t.Fatal("constant digest must differ when explicitly included for different constants")
	}

	// Default: plan graf pertama boleh dipakai ulang untuk graf kedua
	// (payload konstanta bukan bagian identitas; nilai konstanta tetap
	// dibaca dari graf target saat eksekusi).
	cache := NewCompileCache(0)
	if _, stored, err := cache.PutForGraph(g1, plan1, CompileCacheOptions{}, nil); !stored || err != nil {
		t.Fatalf("PutForGraph: %v %v", stored, err)
	}
	if _, found, err := cache.GetForGraph(g2, CompileCacheOptions{}, nil); !found || err != nil {
		t.Fatalf("GetForGraph default must hit: found=%v err=%v", found, err)
	}
	// Dengan IncludeConstants, graf kedua TIDAK boleh hit plan graf pertama.
	if _, found, err := cache.GetForGraph(g2, CompileCacheOptions{IncludeConstants: true}, nil); found || err != nil {
		t.Fatalf("GetForGraph with constants must miss, found=%v err=%v", found, err)
	}
}

// buildT59SizedGraph membangun a + a dengan ukuran vektor n (fingerprint
// berbeda per n).
func buildT59SizedGraph(t *testing.T, n int64) *Graph {
	t.Helper()
	g := NewGraph(fmt.Sprintf("t59-sized-%d", n))
	a, err := g.AddValue(dtype.Float32, []int64{n})
	if err != nil {
		t.Fatal(err)
	}
	add, err := g.AddNode(OpAdd, a, a)
	if err != nil {
		t.Fatalf("AddNode add: %v", err)
	}
	if _, err := g.AddNode(OpOutput, add.Outputs[0]); err != nil {
		t.Fatalf("AddNode output: %v", err)
	}
	return g
}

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
	byFP := NewCompileCache(0)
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
	cache := NewCompileCache(0)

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
