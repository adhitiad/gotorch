package compiler

import (
	"context"
	"testing"

	"github.com/adhitiad/gotorch/src/dtype"
)

// runEager executes a graph eagerly (node-by-node, no plan).
func runEager(ctx context.Context, g *Graph, inputs map[ValueID]any) error {
	stepResults := make(map[ValueID]any, len(inputs))
	for id, val := range inputs {
		stepResults[id] = val
	}
	outputs := make(map[ValueID]any)
	for _, n := range g.Nodes() {
		if n.Op == OpPlaceholder || n.Op == OpOutput {
			continue
		}
		if err := benchExec.Execute(ctx, &ExecutionStep{ID: n.ID, Op: n.Op, Inputs: valueIDs(n.Inputs), Outputs: valueIDs(n.Outputs)}, nil, outputs); err != nil {
			return err
		}
		for _, out := range n.Outputs {
			if val, ok := outputs[out.ID]; ok {
				stepResults[out.ID] = val
			}
		}
	}
	return nil
}

// ---------------------------------------------------------------------------
// 3.F: Eager vs compiled vs optimized execution benchmarks
// ---------------------------------------------------------------------------

// BenchmarkEagerExecution measures eager (reference) dispatch overhead:
// node-by-node traversal with the fake benchExecutor and nil inputs. It
// isolates engine/traversal cost only; real compute execution is measured
// by the Fused/Unfused and Session corpus benchmarks.
func BenchmarkEagerExecution(b *testing.B) {
	g := benchElementwiseGraph(b, 64)
	inputs := make(map[ValueID]any)
	for _, v := range g.Values() {
		if v.From == nil {
			inputs[v.ID] = nil
		}
	}
	b.ReportAllocs()
	samplePeak, reportPeak := benchPeakHeapBytes(b)
	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		if err := runEager(context.Background(), g, inputs); err != nil {
			b.Fatalf("runEager: %v", err)
		}
		samplePeak()
	}
	reportPeak()
}

// BenchmarkCompiledExecution measures compiled dispatch overhead: build
// plan once, execute many times (compile cost amortized) with the fake
// benchExecutor. Real compute is covered by the Fused/Unfused benchmarks.
func BenchmarkCompiledExecution(b *testing.B) {
	g := benchElementwiseGraph(b, 64)
	plan, err := NewExecutionPlan(g, nil, 4)
	if err != nil {
		b.Fatalf("NewExecutionPlan: %v", err)
	}
	exec := &benchExecutor{}
	engine := NewExecutionEngine(plan, exec)
	for _, v := range g.Values() {
		if v.From == nil {
			engine.SetInputValue(v.ID, nil)
		}
	}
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

// BenchmarkOptimizedExecution measures optimized dispatch overhead:
// fusion + CSE applied before planning, then execute many times with the
// fake benchExecutor. Real fused-vs-unfused compute is measured by the
// Fused/Unfused execution benchmarks below.
func BenchmarkOptimizedExecution(b *testing.B) {
	g := benchElementwiseGraph(b, 64)
	if _, err := FuseGraph(g); err != nil {
		b.Fatalf("FuseGraph: %v", err)
	}
	if err := ConstantFold(g); err != nil {
		b.Fatalf("ConstantFold: %v", err)
	}
	if err := EliminateDeadCode(g); err != nil {
		b.Fatalf("EliminateDeadCode: %v", err)
	}
	plan, err := NewExecutionPlan(g, nil, 4)
	if err != nil {
		b.Fatalf("NewExecutionPlan: %v", err)
	}
	exec := &benchExecutor{}
	engine := NewExecutionEngine(plan, exec)
	for _, v := range g.Values() {
		if v.From == nil {
			engine.SetInputValue(v.ID, nil)
		}
	}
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

// ---------------------------------------------------------------------------
// Compile time vs first-run vs steady-state runtime
// ---------------------------------------------------------------------------

// BenchmarkCompileTime measures only the cost of building an execution plan.
func BenchmarkCompileTime(b *testing.B) {
	g := benchElementwiseGraph(b, 64)
	b.ReportAllocs()
	samplePeak, reportPeak := benchPeakHeapBytes(b)
	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		if _, err := NewExecutionPlan(g, nil, 4); err != nil {
			b.Fatalf("NewExecutionPlan: %v", err)
		}
		samplePeak()
	}
	reportPeak()
}

// BenchmarkFirstRunVsSteadyState separates first-run latency from steady-state
// execution. The plan is built once; one execution is run as "cold" and the
// rest as steady-state.
func BenchmarkFirstRunVsSteadyState(b *testing.B) {
	g := benchElementwiseGraph(b, 64)
	plan, err := NewExecutionPlan(g, nil, 4)
	if err != nil {
		b.Fatalf("NewExecutionPlan: %v", err)
	}
	exec := &benchExecutor{}
	engine := NewExecutionEngine(plan, exec)
	for _, v := range g.Values() {
		if v.From == nil {
			engine.SetInputValue(v.ID, nil)
		}
	}
	b.ReportAllocs()
	samplePeak, reportPeak := benchPeakHeapBytes(b)
	b.ResetTimer()
	if err := engine.Run(context.Background(), nil); err != nil {
		b.Fatalf("first run: %v", err)
	}
	cold := b.Elapsed()
	b.ReportMetric(float64(cold.Nanoseconds()), "first-run-ns/op")
	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		if err := engine.Run(context.Background(), nil); err != nil {
			b.Fatalf("steady-state run: %v", err)
		}
		samplePeak()
	}
	reportPeak()
}

// ---------------------------------------------------------------------------
// Fusion benefit and overhead: small vs large graphs
// ---------------------------------------------------------------------------

// BenchmarkFusionBenefitSmall measures fusion cost and node-count
// reduction on a small graph (4 nodes). Each timed iteration fuses a fresh
// clone; nodes-fused is measured once on a probe clone before timing.
func BenchmarkFusionBenefitSmall(b *testing.B) {
	g := benchElementwiseGraph(b, 16)
	probe := benchCloneGraph(b, g)
	before := probe.Len()
	if _, err := FuseGraph(probe); err != nil {
		b.Fatalf("FuseGraph: %v", err)
	}
	nodesFused := float64(before - probe.Len())
	b.ReportAllocs()
	samplePeak, reportPeak := benchPeakHeapBytes(b)
	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		b.StopTimer()
		g2 := benchCloneGraph(b, g)
		b.StartTimer()
		if _, err := FuseGraph(g2); err != nil {
			b.Fatalf("FuseGraph: %v", err)
		}
		samplePeak()
	}
	b.ReportMetric(nodesFused, "nodes-fused")
	reportPeak()
}

// BenchmarkFusionBenefitLarge measures fusion cost and node-count
// reduction on a large graph (50 chained adds). Each timed iteration
// fuses a fresh clone; nodes-fused is measured once on a probe clone.
func BenchmarkFusionBenefitLarge(b *testing.B) {
	size := 16
	g := NewGraph("bench-fuse-large")
	prev, _ := g.AddValue(dtype.Float32, []int64{int64(size), int64(size)})
	var last *Node
	for i := 0; i < 50; i++ {
		v, _ := g.AddValue(dtype.Float32, []int64{int64(size), int64(size)})
		n, _ := g.AddNode(OpAdd, prev, v)
		prev = n.Outputs[0]
		last = n
	}
	if _, err := g.AddNode(OpOutput, last.Outputs[0]); err != nil {
		b.Fatalf("AddNode output: %v", err)
	}
	if err := AssignInferredOutputs(g); err != nil {
		b.Fatalf("AssignInferredOutputs: %v", err)
	}
	probe := benchCloneGraph(b, g)
	before := probe.Len()
	if _, err := FuseGraph(probe); err != nil {
		b.Fatalf("FuseGraph: %v", err)
	}
	nodesFused := float64(before - probe.Len())
	b.ReportAllocs()
	samplePeak, reportPeak := benchPeakHeapBytes(b)
	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		b.StopTimer()
		g2 := benchCloneGraph(b, g)
		b.StartTimer()
		if _, err := FuseGraph(g2); err != nil {
			b.Fatalf("FuseGraph: %v", err)
		}
		samplePeak()
	}
	b.ReportMetric(nodesFused, "nodes-fused")
	reportPeak()
}

// BenchmarkFusionOverhead measures the cost of running fusion itself (not
// execution benefit). The clone is fixture setup and stays outside the
// timed region, so the number is fusion-only, not clone+fusion.
func BenchmarkFusionOverhead(b *testing.B) {
	g := benchElementwiseGraph(b, 64)
	b.ReportAllocs()
	samplePeak, reportPeak := benchPeakHeapBytes(b)
	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		b.StopTimer()
		g2 := benchCloneGraph(b, g)
		b.StartTimer()
		if _, err := FuseGraph(g2); err != nil {
			b.Fatalf("FuseGraph: %v", err)
		}
		samplePeak()
	}
	reportPeak()
}

// ---------------------------------------------------------------------------
// Peak memory and allocations for graphs with branch and reuse
// ---------------------------------------------------------------------------

// BenchmarkMemoryBranchAndReuse measures memory-plan creation cost and
// the resulting peak/total bytes for a graph with branching and tensor
// reuse. (An earlier version of this benchmark timed only the
// PeakBytes/AllocatorID getters; it now times NewMemoryPlan itself and
// reports the plan statistics after the loop, since ResetTimer clears
// metrics registered before it.)
func BenchmarkMemoryBranchAndReuse(b *testing.B) {
	g := benchBranchGraph(b, 128)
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

// ---------------------------------------------------------------------------
// Workload-specific benchmarks: elementwise, reduction, matmul, neural network
// ---------------------------------------------------------------------------

// BenchmarkElementwiseCompileExecute measures compile+execute for an
// elementwise workload.
func BenchmarkElementwiseCompileExecute(b *testing.B) {
	g := benchElementwiseGraph(b, 128)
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

// BenchmarkReductionCompileExecute measures compile+execute for a reduction
// workload.
func BenchmarkReductionCompileExecute(b *testing.B) {
	g := benchReductionGraph(b, 128)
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
