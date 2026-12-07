package compiler

import (
	"context"
	"fmt"
	"math"
	"testing"

	"github.com/adhitiad/gotorch/src/compute"
	"github.com/adhitiad/gotorch/src/dtype"
	"github.com/adhitiad/gotorch/src/tensor"
)

// benchBuildChainGraph membangun graf rantai adds: in0 + in1 + ... + inN
// lalu Relu dan Output, tanpa AssignInferredOutputs. Mengembalikan graf,
// ID nilai input secara berurutan, dan ID output relu.
func benchBuildChainGraph(b *testing.B, adds, vec int) (*Graph, []ValueID, ValueID) {
	b.Helper()
	g := NewGraph("bench-chain-t12")
	var inputIDs []ValueID
	prev, err := g.AddValue(dtype.Float32, []int64{int64(vec)})
	if err != nil {
		b.Fatalf("AddValue: %v", err)
	}
	inputIDs = append(inputIDs, prev.ID)
	for i := 0; i < adds; i++ {
		v, err := g.AddValue(dtype.Float32, []int64{int64(vec)})
		if err != nil {
			b.Fatalf("AddValue: %v", err)
		}
		inputIDs = append(inputIDs, v.ID)
		n, err := g.AddNode(OpAdd, prev, v)
		if err != nil {
			b.Fatalf("AddNode add: %v", err)
		}
		prev = n.Outputs[0]
	}
	relu, err := g.AddNode(OpRelu, prev)
	if err != nil {
		b.Fatalf("AddNode relu: %v", err)
	}
	if _, err := g.AddNode(OpOutput, relu.Outputs[0]); err != nil {
		b.Fatalf("AddNode output: %v", err)
	}
	return g, inputIDs, relu.Outputs[0].ID
}

// benchGraphOutputID mengembalikan ID nilai yang diberi makan ke node
// OpOutput pertama pada graf (setelah pipeline berjalan sekalipun).
func benchGraphOutputID(b *testing.B, g *Graph) ValueID {
	b.Helper()
	for _, n := range g.Nodes() {
		if n.Op == OpOutput && len(n.Inputs) == 1 {
			return n.Inputs[0].ID
		}
	}
	b.Fatal("graph has no output node")
	return 0
}

// benchVerifyVector membandingkan tensor hasil dengan vektor ekspektasi
// yang dihitung independen di test (toleransi absolut+relatif float32).
func benchVerifyVector(b *testing.B, got *tensor.Tensor, want []float32) {
	b.Helper()
	gv, err := tensor.Read[float32](got)
	if err != nil {
		b.Fatalf("read output: %v", err)
	}
	if len(gv) != len(want) {
		b.Fatalf("output len = %d, want %d", len(gv), len(want))
	}
	for i := range gv {
		tol := 1e-3 + 1e-4*math.Abs(float64(want[i]))
		if diff := math.Abs(float64(gv[i] - want[i])); diff > tol {
			b.Fatalf("index %d: got=%v want=%v diff=%v tol=%v", i, gv[i], want[i], diff, tol)
		}
	}
}

// benchTensorCloseAbs adalah versi *testing.B dari assertTensorClose.
func benchTensorCloseAbs(b *testing.B, got, want *tensor.Tensor, tol float64) {
	b.Helper()
	gv, err := tensor.Read[float32](got)
	if err != nil {
		b.Fatalf("read got: %v", err)
	}
	wv, err := tensor.Read[float32](want)
	if err != nil {
		b.Fatalf("read want: %v", err)
	}
	if len(gv) != len(wv) {
		b.Fatalf("len got=%d want=%d", len(gv), len(wv))
	}
	for i := range gv {
		if diff := math.Abs(float64(gv[i] - wv[i])); diff > tol {
			b.Fatalf("index %d: got=%v want=%v diff=%v tol=%v", i, gv[i], wv[i], diff, tol)
		}
	}
}

func benchEngineOutputTensor(b *testing.B, engine *ExecutionEngine, outID ValueID) *tensor.Tensor {
	b.Helper()
	raw, ok := engine.Outputs()[outID]
	if !ok {
		b.Fatalf("engine outputs missing value %d", outID)
	}
	tt, ok := raw.(*tensor.Tensor)
	if !ok {
		b.Fatalf("engine output %d is %T, want *tensor.Tensor", outID, raw)
	}
	return tt
}

// BenchmarkGraphConstruction mengukur konstruksi graf mentah
// (NewGraph/AddValue/AddNode) sebagai fungsi jumlah node add.
func BenchmarkGraphConstruction(b *testing.B) {
	for _, adds := range []int{4, 64, 256} {
		b.Run(fmt.Sprintf("nodes=%d/vec=64", adds), func(b *testing.B) {
			b.ReportAllocs()
			samplePeak, reportPeak := benchPeakHeapBytes(b)
			b.ResetTimer()
			for i := 0; i < b.N; i++ {
				_, _, _ = benchBuildChainGraph(b, adds, 64)
				samplePeak()
			}
			reportPeak()
		})
	}
}

// BenchmarkGraphValidation mengukur validasi struktur (Validate) dan
// validasi semantik (ValidateSemantics) pada graf yang sudah terinferensi.
func BenchmarkGraphValidation(b *testing.B) {
	for _, adds := range []int{4, 64, 256} {
		g, _, _ := benchBuildChainGraph(b, adds, 64)
		if err := AssignInferredOutputs(g); err != nil {
			b.Fatalf("AssignInferredOutputs: %v", err)
		}
		b.Run(fmt.Sprintf("validate/nodes=%d", adds), func(b *testing.B) {
			b.ReportAllocs()
			samplePeak, reportPeak := benchPeakHeapBytes(b)
			b.ResetTimer()
			for i := 0; i < b.N; i++ {
				if err := g.Validate(); err != nil {
					b.Fatalf("Validate: %v", err)
				}
				samplePeak()
			}
			reportPeak()
		})
		b.Run(fmt.Sprintf("semantics/nodes=%d", adds), func(b *testing.B) {
			b.ReportAllocs()
			samplePeak, reportPeak := benchPeakHeapBytes(b)
			b.ResetTimer()
			for i := 0; i < b.N; i++ {
				if err := g.ValidateSemantics(); err != nil {
					b.Fatalf("ValidateSemantics: %v", err)
				}
				samplePeak()
			}
			reportPeak()
		})
	}
}

// BenchmarkMemoryPlanCreation mengukur pembuatan memory plan pada graf
// rantai dan melaporkan statistik plan (hasil plan terakhir) setelah loop.
func BenchmarkMemoryPlanCreation(b *testing.B) {
	g, _, _ := benchBuildChainGraph(b, 64, 256)
	if err := AssignInferredOutputs(g); err != nil {
		b.Fatalf("AssignInferredOutputs: %v", err)
	}
	plan, err := NewExecutionPlan(g, nil, 4)
	if err != nil {
		b.Fatalf("NewExecutionPlan: %v", err)
	}
	b.ReportAllocs()
	samplePeak, reportPeak := benchPeakHeapBytes(b)
	b.ResetTimer()
	var mp *MemoryPlan
	for i := 0; i < b.N; i++ {
		mp, err = NewMemoryPlan(g, plan)
		if err != nil {
			b.Fatalf("NewMemoryPlan: %v", err)
		}
		samplePeak()
	}
	b.ReportMetric(float64(mp.PeakBytes()), "peak-bytes")
	b.ReportMetric(float64(mp.MaxAllocators()), "max-allocators")
	b.ReportMetric(float64(mp.TotalBytes()), "total-bytes")
	reportPeak()
}

// BenchmarkCompileCache memisahkan biaya compile miss (lowering penuh
// pada clone baru setelah Clear) dari hit (plan ter-remap dari cache).
// Delta hit/miss dari Stats() dilaporkan sebagai metrik setelah loop.
func BenchmarkCompileCache(b *testing.B) {
	registry, err := compute.NewDefaultCPURegistry()
	if err != nil {
		b.Fatalf("NewDefaultCPURegistry: %v", err)
	}
	b.Cleanup(func() { _ = registry.Close() })
	sel := NewKernelSelector(nil)
	opts := CompileCacheOptions{}
	for _, nodes := range []int{16, 64} {
		fixture, _, _ := benchBuildChainGraph(b, nodes, 64)
		if err := AssignInferredOutputs(fixture); err != nil {
			b.Fatalf("AssignInferredOutputs: %v", err)
		}
		b.Run(fmt.Sprintf("miss/nodes=%d", nodes), func(b *testing.B) {
			cache := NewCompileCacheWithLimits(1<<20, 128)
			before := cache.Stats()
			b.ReportAllocs()
			samplePeak, reportPeak := benchPeakHeapBytes(b)
			b.ResetTimer()
			for i := 0; i < b.N; i++ {
				b.StopTimer()
				g2 := benchCloneGraph(b, fixture)
				cache.Clear()
				b.StartTimer()
				if _, err := LowerGraphCached(g2, sel, 1, cache, registry, opts); err != nil {
					b.Fatalf("LowerGraphCached miss: %v", err)
				}
				samplePeak()
			}
			after := cache.Stats()
			b.ReportMetric(float64(after.Misses-before.Misses), "cache-misses")
			b.ReportMetric(float64(after.Hits-before.Hits), "cache-hits")
			reportPeak()
		})
		b.Run(fmt.Sprintf("hit/nodes=%d", nodes), func(b *testing.B) {
			cache := NewCompileCacheWithLimits(1<<20, 128)
			if _, err := LowerGraphCached(fixture, sel, 1, cache, registry, opts); err != nil {
				b.Fatalf("prewarm LowerGraphCached: %v", err)
			}
			before := cache.Stats()
			b.ReportAllocs()
			samplePeak, reportPeak := benchPeakHeapBytes(b)
			b.ResetTimer()
			for i := 0; i < b.N; i++ {
				if _, err := LowerGraphCached(fixture, sel, 1, cache, registry, opts); err != nil {
					b.Fatalf("LowerGraphCached hit: %v", err)
				}
				samplePeak()
			}
			after := cache.Stats()
			b.ReportMetric(float64(after.Hits-before.Hits), "cache-hits")
			b.ReportMetric(float64(after.Misses-before.Misses), "cache-misses")
			reportPeak()
		})
	}
}

// benchChainEngine membangun engine eksekusi nyata (CPUExecutor +
// registry CPU default) untuk graf rantai, dengan pipeline fusion default
// atau preset NoFusion. Satu run tak-tertimed memverifikasi output
// terhadap jumlah independen yang dihitung di test sebelum timing.
func benchChainEngine(b *testing.B, adds, vec int, fused bool) (*ExecutionEngine, int) {
	b.Helper()
	g, inputIDs, _ := benchBuildChainGraph(b, adds, vec)
	inputs := make(map[ValueID]any, len(inputIDs))
	expected := make([]float32, vec)
	for i, id := range inputIDs {
		data := benchPatternData(vec, float32(i))
		for j := range expected {
			expected[j] += data[j]
		}
		tt, err := tensor.From[float32](data, int64(vec))
		if err != nil {
			b.Fatalf("tensor input %d: %v", i, err)
		}
		b.Cleanup(func() { _ = tt.Close() })
		inputs[id] = tt
	}
	for j := range expected {
		if expected[j] < 0 {
			expected[j] = 0
		}
	}
	var cfg *PassConfig
	if !fused {
		cfg = &PassConfig{Preset: PassPresetNoFusion}
	}
	if _, err := RunPipeline(g, cfg); err != nil {
		b.Fatalf("RunPipeline: %v", err)
	}
	plan, err := LowerGraph(g, NewKernelSelector(nil), 1)
	if err != nil {
		b.Fatalf("LowerGraph: %v", err)
	}
	registry, err := compute.NewDefaultCPURegistry()
	if err != nil {
		b.Fatalf("NewDefaultCPURegistry: %v", err)
	}
	b.Cleanup(func() { _ = registry.Close() })
	exec, err := NewCPUExecutor(plan, registry)
	if err != nil {
		b.Fatalf("NewCPUExecutor: %v", err)
	}
	engine := NewExecutionEngine(plan, exec)
	for id, v := range inputs {
		engine.SetInputValue(id, v)
	}
	if err := engine.Run(context.Background(), nil); err != nil {
		b.Fatalf("verification run: %v", err)
	}
	benchVerifyVector(b, benchEngineOutputTensor(b, engine, benchGraphOutputID(b, g)), expected)
	return engine, plan.Len()
}

// BenchmarkFusionChainLadder mengukur manfaat fusion sebagai fungsi
// panjang rantai add (+relu akhir): path fused (pipeline default) melawan
// path unfused (preset NoFusion) pada workload dan input yang identik,
// dengan output terverifikasi sebelum timing di kedua path.
func BenchmarkFusionChainLadder(b *testing.B) {
	for _, adds := range []int{2, 8, 32, 128} {
		for _, path := range []string{"fused", "unfused"} {
			b.Run(fmt.Sprintf("nodes=%d/vec=16384/path=%s", adds, path), func(b *testing.B) {
				engine, steps := benchChainEngine(b, adds, 16384, path == "fused")
				b.ReportAllocs()
				samplePeak, reportPeak := benchPeakHeapBytes(b)
				b.ResetTimer()
				for i := 0; i < b.N; i++ {
					if err := engine.Run(context.Background(), nil); err != nil {
						b.Fatalf("engine.Run: %v", err)
					}
					samplePeak()
				}
				b.ReportMetric(float64(steps), "steps")
				reportPeak()
			})
		}
	}
}

// benchParallelChainsGraph membangun graf dengan chains rantai a+b->relu
// independen (paralelisme antar-step untuk RunParallel), lengkap dengan
// tensor input, ID output per rantai, dan ekspektasi per rantai.
func benchParallelChainsGraph(b *testing.B, chains, vec int) (*Graph, map[ValueID]any, []ValueID, [][]float32) {
	b.Helper()
	g := NewGraph("bench-parallel-chains-t12")
	inputs := make(map[ValueID]any, chains*2)
	var outIDs []ValueID
	expected := make([][]float32, chains)
	for c := 0; c < chains; c++ {
		aVal, err := g.AddValue(dtype.Float32, []int64{int64(vec)})
		if err != nil {
			b.Fatalf("AddValue a: %v", err)
		}
		bVal, err := g.AddValue(dtype.Float32, []int64{int64(vec)})
		if err != nil {
			b.Fatalf("AddValue b: %v", err)
		}
		add, err := g.AddNode(OpAdd, aVal, bVal)
		if err != nil {
			b.Fatalf("AddNode add: %v", err)
		}
		relu, err := g.AddNode(OpRelu, add.Outputs[0])
		if err != nil {
			b.Fatalf("AddNode relu: %v", err)
		}
		if _, err := g.AddNode(OpOutput, relu.Outputs[0]); err != nil {
			b.Fatalf("AddNode output: %v", err)
		}
		outIDs = append(outIDs, relu.Outputs[0].ID)
		dataA := benchPatternData(vec, float32(c))
		dataB := benchPatternData(vec, float32(c+10))
		want := make([]float32, vec)
		for j := range want {
			if v := dataA[j] + dataB[j]; v > 0 {
				want[j] = v
			}
		}
		expected[c] = want
		ta, err := tensor.From[float32](dataA, int64(vec))
		if err != nil {
			b.Fatalf("tensor a%d: %v", c, err)
		}
		b.Cleanup(func() { _ = ta.Close() })
		tb, err := tensor.From[float32](dataB, int64(vec))
		if err != nil {
			b.Fatalf("tensor b%d: %v", c, err)
		}
		b.Cleanup(func() { _ = tb.Close() })
		inputs[aVal.ID] = ta
		inputs[bVal.ID] = tb
	}
	return g, inputs, outIDs, expected
}

// BenchmarkExecutionWorkerScaling mengukur scaling worker eksekusi
// paralel pada graf rantai-rantai independen: Run sekuensial dengan satu
// worker dibandingkan RunParallel dengan 2/4/8 worker (plan.MaxWorkers).
// Output setiap konfigurasi diverifikasi sebelum timing.
func BenchmarkExecutionWorkerScaling(b *testing.B) {
	cases := []struct {
		workers int
		mode    string
	}{
		{1, "sequential"},
		{2, "parallel"},
		{4, "parallel"},
		{8, "parallel"},
	}
	for _, tc := range cases {
		b.Run(fmt.Sprintf("chains=8/vec=4096/workers=%d/mode=%s", tc.workers, tc.mode), func(b *testing.B) {
			g, inputs, outIDs, expected := benchParallelChainsGraph(b, 8, 4096)
			plan, err := LowerGraph(g, NewKernelSelector(nil), tc.workers)
			if err != nil {
				b.Fatalf("LowerGraph: %v", err)
			}
			registry, err := compute.NewDefaultCPURegistry()
			if err != nil {
				b.Fatalf("NewDefaultCPURegistry: %v", err)
			}
			b.Cleanup(func() { _ = registry.Close() })
			exec, err := NewCPUExecutor(plan, registry)
			if err != nil {
				b.Fatalf("NewCPUExecutor: %v", err)
			}
			engine := NewExecutionEngine(plan, exec)
			for id, v := range inputs {
				engine.SetInputValue(id, v)
			}
			runOnce := func() {
				if tc.mode == "sequential" {
					if err := engine.Run(context.Background(), nil); err != nil {
						b.Fatalf("engine.Run: %v", err)
					}
				} else {
					if err := engine.RunParallel(context.Background(), nil); err != nil {
						b.Fatalf("engine.RunParallel: %v", err)
					}
				}
			}
			runOnce()
			for c, outID := range outIDs {
				benchVerifyVector(b, benchEngineOutputTensor(b, engine, outID), expected[c])
			}
			b.ReportAllocs()
			samplePeak, reportPeak := benchPeakHeapBytes(b)
			b.ResetTimer()
			for i := 0; i < b.N; i++ {
				runOnce()
				samplePeak()
			}
			b.ReportMetric(float64(tc.workers), "workers")
			reportPeak()
		})
	}
}

// BenchmarkSessionCorpusCompile mengukur biaya Session.Compile per kasus
// korpus TASK_5 (t510Corpus). Graf dibangun ulang di luar timer setiap
// iterasi karena Compile menjalankan lowering pada graf pemanggil.
func BenchmarkSessionCorpusCompile(b *testing.B) {
	for _, tc := range t510Corpus() {
		b.Run(tc.name, func(b *testing.B) {
			session := NewSession(SessionConfig{})
			if err := session.Start(context.Background()); err != nil {
				b.Fatal(err)
			}
			defer session.Close()
			ctx := context.Background()
			b.ReportAllocs()
			samplePeak, reportPeak := benchPeakHeapBytes(b)
			b.ResetTimer()
			for i := 0; i < b.N; i++ {
				b.StopTimer()
				g, _, _ := tc.build(&testing.T{})
				b.StartTimer()
				if _, err := session.Compile(ctx, g); err != nil {
					b.Fatalf("Session.Compile: %v", err)
				}
				samplePeak()
			}
			reportPeak()
		})
	}
}

// BenchmarkSessionCorpusRunSteadyState mengukur eksekusi steady-state sesi
// per kasus korpus TASK_5. Sebelum timing, output sesi dibandingkan
// terhadap RunEager dari clone graf yang sama (pola korpus T5.10), dan
// satu run pemanasan dijalankan di luar timer.
func BenchmarkSessionCorpusRunSteadyState(b *testing.B) {
	for _, tc := range t510Corpus() {
		b.Run(tc.name, func(b *testing.B) {
			ctx := context.Background()
			g, vals, shapes := tc.build(&testing.T{})
			if err := AssignInferredOutputs(g); err != nil {
				b.Fatalf("AssignInferredOutputs: %v", err)
			}
			clone := benchCloneGraph(b, g)
			inputs := make(map[ValueID]any, len(vals))
			for id, v := range vals {
				tt, err := tensor.From[float32](f32s(v), shapes[id]...)
				if err != nil {
					b.Fatalf("tensor input %d: %v", id, err)
				}
				b.Cleanup(func() { _ = tt.Close() })
				inputs[id] = tt
			}
			session := NewSession(SessionConfig{})
			if err := session.Start(ctx); err != nil {
				b.Fatal(err)
			}
			defer session.Close()
			compiled, err := session.Compile(ctx, g)
			if err != nil {
				b.Fatalf("Session.Compile: %v", err)
			}
			compiledOut, _, err := session.Run(ctx, compiled, inputs)
			if err != nil {
				b.Fatalf("Session.Run: %v", err)
			}
			eagerOut, err := RunEager(ctx, clone, inputs)
			if err != nil {
				b.Fatalf("RunEager: %v", err)
			}
			if len(compiledOut) != len(eagerOut) {
				b.Fatalf("output counts: compiled=%d eager=%d", len(compiledOut), len(eagerOut))
			}
			for id, want := range eagerOut {
				got, ok := compiledOut[id]
				if !ok {
					b.Fatalf("compiled missing output value %d", id)
				}
				benchTensorCloseAbs(b, got, want, 1e-5)
			}
			for _, tt := range compiledOut {
				_ = tt.Close()
			}
			for _, tt := range eagerOut {
				_ = tt.Close()
			}
			b.ReportAllocs()
			samplePeak, reportPeak := benchPeakHeapBytes(b)
			b.ResetTimer()
			var dispatches int64
			for i := 0; i < b.N; i++ {
				outs, metrics, err := session.Run(ctx, compiled, inputs)
				if err != nil {
					b.Fatalf("Session.Run: %v", err)
				}
				dispatches = int64(metrics.Dispatches)
				for _, tt := range outs {
					_ = tt.Close()
				}
				samplePeak()
			}
			b.ReportMetric(float64(dispatches), "dispatches")
			reportPeak()
		})
	}
}
