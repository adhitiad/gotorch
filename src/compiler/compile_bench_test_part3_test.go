package compiler

import (
	"context"
	"testing"

	"github.com/adhitiad/gotorch/src/compute"
	"github.com/adhitiad/gotorch/src/dtype"
	"github.com/adhitiad/gotorch/src/tensor"
)

// BenchmarkMatMulCompileExecute measures compile+execute for a matmul workload.
func BenchmarkMatMulCompileExecute(b *testing.B) {
	g := benchMatMulGraph(b, 64, 64, 64)
	exec := &benchExecutor{}
	b.ReportAllocs()
	samplePeak, reportPeak := benchPeakHeapBytes(b)
	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		plan, err := NewExecutionPlan(g, nil, 4)
		if err != nil {
			b.Fatalf("NewExecutionPlan: %v", err)
		}
		engine := NewExecutionEngine(plan, exec)
		for _, v := range g.Values() {
			if v.From == nil {
				engine.SetInputValue(v.ID, nil)
			}
		}
		if err := engine.Run(context.Background(), nil); err != nil {
			b.Fatalf("engine.Run: %v", err)
		}
		samplePeak()
	}
	reportPeak()
}

// BenchmarkNNCompileExecute measures compile+execute for a small neural
// network workload (linear->relu->linear->relu).
func BenchmarkNNCompileExecute(b *testing.B) {
	g := benchNNGraph(b, 64, 128, 10)
	exec := &benchExecutor{}
	b.ReportAllocs()
	samplePeak, reportPeak := benchPeakHeapBytes(b)
	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		plan, err := NewExecutionPlan(g, nil, 4)
		if err != nil {
			b.Fatalf("NewExecutionPlan: %v", err)
		}
		engine := NewExecutionEngine(plan, exec)
		for _, v := range g.Values() {
			if v.From == nil {
				engine.SetInputValue(v.ID, nil)
			}
		}
		if err := engine.Run(context.Background(), nil); err != nil {
			b.Fatalf("engine.Run: %v", err)
		}
		samplePeak()
	}
	reportPeak()
}

// BenchmarkExecutionEngineRun measures the cost of executing a pre-built plan
// (execution-only, compile cost excluded). The plan is built once outside the
// timed loop.
func BenchmarkExecutionEngineRun(b *testing.B) {
	g, in1, in2, in3, outVal := benchGraph()
	plan, err := NewExecutionPlan(g, nil, 4)
	if err != nil {
		b.Fatalf("NewExecutionPlan: %v", err)
	}
	exec := &benchExecutor{}
	engine := NewExecutionEngine(plan, exec)
	engine.SetInputValue(in1.ID, nil)
	engine.SetInputValue(in2.ID, nil)
	engine.SetInputValue(in3.ID, nil)
	_ = outVal

	b.ReportAllocs()
	samplePeak, reportPeak := benchPeakHeapBytes(b)
	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		if err := engine.Run(context.Background(), nil); err != nil {
			b.Fatalf("engine.Run: %v", err)
		}
		samplePeak()
	}
	reportPeak()
}

// BenchmarkExecutionEngineColdStart measures first-execution latency after the
// plan is built (compile excluded). The cold measurement runs exactly one
// execution before steady-state timing starts, so the gap between first-run and
// steady-state execution can be compared per operation.
func BenchmarkExecutionEngineColdStart(b *testing.B) {
	g, in1, in2, in3, outVal := benchGraph()
	plan, err := NewExecutionPlan(g, nil, 4)
	if err != nil {
		b.Fatalf("NewExecutionPlan: %v", err)
	}
	exec := &benchExecutor{}
	engine := NewExecutionEngine(plan, exec)
	engine.SetInputValue(in1.ID, nil)
	engine.SetInputValue(in2.ID, nil)
	engine.SetInputValue(in3.ID, nil)
	_ = outVal

	b.ReportAllocs()
	samplePeak, reportPeak := benchPeakHeapBytes(b)
	b.ResetTimer()
	if err := engine.Run(context.Background(), nil); err != nil {
		b.Fatalf("engine.Run: %v", err)
	}
	cold := b.Elapsed()
	b.ReportMetric(float64(cold.Nanoseconds()), "cold-start-ns/op")
	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		if err := engine.Run(context.Background(), nil); err != nil {
			b.Fatalf("engine.Run: %v", err)
		}
		samplePeak()
	}
	reportPeak()
}

// BenchmarkCompileAndExecute measures combined compile + execute cost for
// comparison against the separate benchmarks above.
func BenchmarkCompileAndExecute(b *testing.B) {
	g, in1, in2, in3, _ := benchGraph()
	exec := &benchExecutor{}

	b.ReportAllocs()
	samplePeak, reportPeak := benchPeakHeapBytes(b)
	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		plan, err := NewExecutionPlan(g, nil, 4)
		if err != nil {
			b.Fatalf("NewExecutionPlan: %v", err)
		}
		engine := NewExecutionEngine(plan, exec)
		engine.SetInputValue(in1.ID, nil)
		engine.SetInputValue(in2.ID, nil)
		engine.SetInputValue(in3.ID, nil)
		if err := engine.Run(context.Background(), nil); err != nil {
			b.Fatalf("engine.Run: %v", err)
		}
		samplePeak()
	}
	reportPeak()
}

// ---------------------------------------------------------------------------
// Fused vs unfused real execution (single dispatch reference kernels)
// ---------------------------------------------------------------------------

func benchPatternData(n int, seed float32) []float32 {
	data := make([]float32, n)
	for i := range data {
		data[i] = float32(i%13) - 6 + seed
	}
	return data
}

func benchFusedEngine(b *testing.B, g *Graph, cfg *PassConfig, inputs map[ValueID]any) (*ExecutionEngine, int) {
	b.Helper()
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
	return engine, plan.Len()
}

func benchAddReluEngine(b *testing.B, fused bool) (*ExecutionEngine, int, float64, float64) {
	b.Helper()
	const n = 16384
	g := NewGraph("bench-fused-add-relu")
	a, _ := g.AddValue(dtype.Float32, []int64{n})
	bb, _ := g.AddValue(dtype.Float32, []int64{n})
	add, err := g.AddNode(OpAdd, a, bb)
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
	if err := AssignInferredOutputs(g); err != nil {
		b.Fatalf("AssignInferredOutputs: %v", err)
	}
	ta, err := tensor.From[float32](benchPatternData(n, 0), n)
	if err != nil {
		b.Fatalf("tensor a: %v", err)
	}
	b.Cleanup(func() { _ = ta.Close() })
	tb, err := tensor.From[float32](benchPatternData(n, 3), n)
	if err != nil {
		b.Fatalf("tensor b: %v", err)
	}
	b.Cleanup(func() { _ = tb.Close() })
	inputs := map[ValueID]any{a.ID: ta, bb.ID: tb}
	var cfg *PassConfig
	bytesMoved := float64(5 * 4 * n)
	workspace := float64(4 * n)
	if fused {
		bytesMoved = float64(3 * 4 * n)
		workspace = 0
	} else {
		cfg = &PassConfig{Preset: PassPresetNoFusion}
	}
	engine, steps := benchFusedEngine(b, g, cfg, inputs)
	return engine, steps, bytesMoved, workspace
}

func benchMatMulReluEngine(b *testing.B, fused bool) (*ExecutionEngine, int, float64, float64) {
	b.Helper()
	const m, k, n = 64, 64, 64
	g := NewGraph("bench-fused-matmul-relu")
	a, _ := g.AddValue(dtype.Float32, []int64{m, k})
	bb, _ := g.AddValue(dtype.Float32, []int64{k, n})
	mm, err := g.AddNode(OpMatMul, a, bb)
	if err != nil {
		b.Fatalf("AddNode matmul: %v", err)
	}
	relu, err := g.AddNode(OpRelu, mm.Outputs[0])
	if err != nil {
		b.Fatalf("AddNode relu: %v", err)
	}
	if _, err := g.AddNode(OpOutput, relu.Outputs[0]); err != nil {
		b.Fatalf("AddNode output: %v", err)
	}
	if err := AssignInferredOutputs(g); err != nil {
		b.Fatalf("AssignInferredOutputs: %v", err)
	}
	ta, err := tensor.From[float32](benchPatternData(m*k, 0), m, k)
	if err != nil {
		b.Fatalf("tensor a: %v", err)
	}
	b.Cleanup(func() { _ = ta.Close() })
	tb, err := tensor.From[float32](benchPatternData(k*n, 1), k, n)
	if err != nil {
		b.Fatalf("tensor b: %v", err)
	}
	b.Cleanup(func() { _ = tb.Close() })
	inputs := map[ValueID]any{a.ID: ta, bb.ID: tb}
	elements := float64(m * n)
	var cfg *PassConfig
	bytesMoved := 5 * 4 * elements
	workspace := 4 * elements
	if fused {
		bytesMoved = 3 * 4 * elements
		workspace = 0
	} else {
		cfg = &PassConfig{Preset: PassPresetNoFusion}
	}
	engine, steps := benchFusedEngine(b, g, cfg, inputs)
	return engine, steps, bytesMoved, workspace
}

func benchFusedRun(b *testing.B, engine *ExecutionEngine, steps int, bytesMoved, workspace float64) {
	b.Helper()
	b.ReportAllocs()
	samplePeak, reportPeak := benchPeakHeapBytes(b)
	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		if err := engine.Run(context.Background(), nil); err != nil {
			b.Fatalf("engine.Run: %v", err)
		}
		samplePeak()
	}
	// ReportMetric setelah loop: ResetTimer mengosongkan metrik yang
	// didaftarkan sebelumnya.
	b.ReportMetric(bytesMoved, "bytes-moved")
	b.ReportMetric(workspace, "workspace-bytes")
	b.ReportMetric(float64(steps), "steps")
	reportPeak()
}

// BenchmarkFusedAddReluExecution measures single-dispatch fused add+relu
// execution (one kernel, no intermediate tensor) on 16384 float32 elements.
func BenchmarkFusedAddReluExecution(b *testing.B) {
	engine, steps, bytesMoved, workspace := benchAddReluEngine(b, true)
	benchFusedRun(b, engine, steps, bytesMoved, workspace)
}

// BenchmarkUnfusedAddReluExecution measures the same computation without
// fusion (two dispatches plus an intermediate tensor) for comparison.
func BenchmarkUnfusedAddReluExecution(b *testing.B) {
	engine, steps, bytesMoved, workspace := benchAddReluEngine(b, false)
	benchFusedRun(b, engine, steps, bytesMoved, workspace)
}

// BenchmarkFusedMatMulReluExecution measures fused matmul+relu (epilogue in
// the matmul kernel) on 64x64 float32 matrices.
func BenchmarkFusedMatMulReluExecution(b *testing.B) {
	engine, steps, bytesMoved, workspace := benchMatMulReluEngine(b, true)
	benchFusedRun(b, engine, steps, bytesMoved, workspace)
}

// BenchmarkUnfusedMatMulReluExecution measures matmul followed by a separate
// relu dispatch for comparison.
func BenchmarkUnfusedMatMulReluExecution(b *testing.B) {
	engine, steps, bytesMoved, workspace := benchMatMulReluEngine(b, false)
	benchFusedRun(b, engine, steps, bytesMoved, workspace)
}
