package compiler

import (
	"context"
	"fmt"
	"testing"

	"github.com/adhitiad/gotorch/src/compute"
	"github.com/adhitiad/gotorch/src/dtype"
	"github.com/adhitiad/gotorch/src/tensor"
)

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
