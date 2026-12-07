package compiler

import (
	"context"
	"fmt"
	"testing"

	"github.com/adhitiad/gotorch/src/compute"
	"github.com/adhitiad/gotorch/src/dtype"
	"github.com/adhitiad/gotorch/src/errs"
	"github.com/adhitiad/gotorch/src/tensor"
	"runtime"
)

// benchPeakHeapBytes menyampling runtime.ReadMemStats().HeapInuse selama
// benchmark dan melaporkannya sebagai metrik peak-heap-bytes. Nilainya adalah
// heap global proses (bukan per-operasi), mengandung noise dan overhead
// sampling, sehingga hanya dapat dibandingkan dalam konteks run/lingkungan yang
// sama dan bukan pengganti profiling heap per-operasi.
func benchPeakHeapBytes(b *testing.B) (sample func(), report func()) {
	b.Helper()
	var peak uint64
	var ms runtime.MemStats
	runtime.ReadMemStats(&ms)
	peak = ms.HeapInuse
	sample = func() {
		runtime.ReadMemStats(&ms)
		if ms.HeapInuse > peak {
			peak = ms.HeapInuse
		}
	}
	report = func() { b.ReportMetric(float64(peak), "peak-heap-bytes") }
	return sample, report
}

// benchGraphRaw builds a small linear graph without committing inferred
// outputs: a + b -> c, c * d -> e, e -> relu(f). It returns the graph plus
// the placeholder values for execution input. Pass benchmarks that mutate
// the graph clone this template per iteration (timer stopped) so every
// timed iteration runs the pass on the same starting state.
func benchGraphRaw() (*Graph, *Value, *Value, *Value, *Value) {
	g := NewGraph("bench-graph")
	in1, _ := g.AddValue(dtype.Float32, []int64{4, 4})
	in2, _ := g.AddValue(dtype.Float32, []int64{4, 4})
	in3, _ := g.AddValue(dtype.Float32, []int64{4, 4})
	nAdd, _ := g.AddNode(OpAdd, in1, in2)
	nMul, _ := g.AddNode(OpMul, nAdd.Outputs[0], in3)
	nRelu, _ := g.AddNode(OpRelu, nMul.Outputs[0])
	nOut, _ := g.AddNode(OpOutput, nRelu.Outputs[0])
	_ = nOut
	return g, in1, in2, in3, nRelu.Outputs[0]
}

// benchGraph builds benchGraphRaw and commits inferred outputs.
func benchGraph() (*Graph, *Value, *Value, *Value, *Value) {
	g, in1, in2, in3, out := benchGraphRaw()
	if err := AssignInferredOutputs(g); err != nil {
		panic(err)
	}
	return g, in1, in2, in3, out
}

// benchCloneGraph clones a benchmark fixture graph; callers keep the clone
// outside the timed region (StopTimer/StartTimer) when the measured pass
// mutates its input graph.
func benchCloneGraph(b *testing.B, g *Graph) *Graph {
	b.Helper()
	clone, err := g.Clone()
	if err != nil {
		b.Fatalf("Clone: %v", err)
	}
	return clone
}

// BenchmarkNewExecutionPlan measures the cost of building an ExecutionPlan
// from a validated graph (compile-only, no execution).
func BenchmarkNewExecutionPlan(b *testing.B) {
	g, _, _, _, _ := benchGraph()
	b.ReportAllocs()
	samplePeak, reportPeak := benchPeakHeapBytes(b)
	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		_, err := NewExecutionPlan(g, nil, 4)
		if err != nil {
			b.Fatalf("NewExecutionPlan: %v", err)
		}
		samplePeak()
	}
	reportPeak()
}

// BenchmarkInferGraph measures the cost of dtype/shape inference only.
func BenchmarkInferGraph(b *testing.B) {
	g, _, _, _, _ := benchGraph()
	b.ReportAllocs()
	samplePeak, reportPeak := benchPeakHeapBytes(b)
	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		_, err := InferGraph(g)
		if err != nil {
			b.Fatalf("InferGraph: %v", err)
		}
		samplePeak()
	}
	reportPeak()
}

// BenchmarkAssignInferredOutputs measures the cost of assigning inferred
// dtype/shape back onto graph values. Each iteration assigns a fresh raw
// clone (timer stopped during cloning) so the commit always starts from
// the uninferred state a real caller would have.
func BenchmarkAssignInferredOutputs(b *testing.B) {
	g, _, _, _, _ := benchGraphRaw()
	b.ReportAllocs()
	samplePeak, reportPeak := benchPeakHeapBytes(b)
	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		b.StopTimer()
		g2 := benchCloneGraph(b, g)
		b.StartTimer()
		if err := AssignInferredOutputs(g2); err != nil {
			b.Fatalf("AssignInferredOutputs: %v", err)
		}
		samplePeak()
	}
	reportPeak()
}

// BenchmarkConstantFold measures the cost of constant folding only. The
// pass mutates its graph, so each timed iteration folds a fresh clone.
func BenchmarkConstantFold(b *testing.B) {
	g, _, _, _, _ := benchGraph()
	b.ReportAllocs()
	samplePeak, reportPeak := benchPeakHeapBytes(b)
	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		b.StopTimer()
		g2 := benchCloneGraph(b, g)
		b.StartTimer()
		if err := ConstantFold(g2); err != nil {
			b.Fatalf("ConstantFold: %v", err)
		}
		samplePeak()
	}
	reportPeak()
}

// BenchmarkEliminateDeadCode measures the cost of dead-code elimination only.
// The pass mutates its graph, so each timed iteration runs on a fresh clone.
func BenchmarkEliminateDeadCode(b *testing.B) {
	g, _, _, _, _ := benchGraph()
	b.ReportAllocs()
	samplePeak, reportPeak := benchPeakHeapBytes(b)
	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		b.StopTimer()
		g2 := benchCloneGraph(b, g)
		b.StartTimer()
		if err := EliminateDeadCode(g2); err != nil {
			b.Fatalf("EliminateDeadCode: %v", err)
		}
		samplePeak()
	}
	reportPeak()
}

// BenchmarkFuseGraph measures the cost of operation fusion only. The pass
// mutates its graph, so each timed iteration fuses a fresh clone.
func BenchmarkFuseGraph(b *testing.B) {
	g, _, _, _, _ := benchGraph()
	b.ReportAllocs()
	samplePeak, reportPeak := benchPeakHeapBytes(b)
	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		b.StopTimer()
		g2 := benchCloneGraph(b, g)
		b.StartTimer()
		_, err := FuseGraph(g2)
		if err != nil {
			b.Fatalf("FuseGraph: %v", err)
		}
		samplePeak()
	}
	reportPeak()
}

// BenchmarkFullCompilePipeline measures the cost of running the complete
// compile pipeline (infer, assign, fold, DCE, fuse, plan) as one unit.
// Each timed iteration starts from a fresh raw clone (timer stopped during
// cloning) because the passes mutate the graph: measuring repeated passes
// on one graph would mostly measure already-transformed no-ops.
func BenchmarkFullCompilePipeline(b *testing.B) {
	g, _, _, _, _ := benchGraphRaw()
	b.ReportAllocs()
	samplePeak, reportPeak := benchPeakHeapBytes(b)
	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		b.StopTimer()
		g2 := benchCloneGraph(b, g)
		b.StartTimer()
		if _, err := InferGraph(g2); err != nil {
			b.Fatalf("InferGraph: %v", err)
		}
		if err := AssignInferredOutputs(g2); err != nil {
			b.Fatalf("AssignInferredOutputs: %v", err)
		}
		if err := ConstantFold(g2); err != nil {
			b.Fatalf("ConstantFold: %v", err)
		}
		if err := EliminateDeadCode(g2); err != nil {
			b.Fatalf("EliminateDeadCode: %v", err)
		}
		if _, err := FuseGraph(g2); err != nil {
			b.Fatalf("FuseGraph: %v", err)
		}
		if _, err := NewExecutionPlan(g2, nil, 4); err != nil {
			b.Fatalf("NewExecutionPlan: %v", err)
		}
		samplePeak()
	}
	reportPeak()
}

// benchExecutor is a minimal Executor that records execution without
// performing real compute, used to isolate execution overhead.
type benchExecutor struct {
	runCount int
}

func (e *benchExecutor) Execute(ctx context.Context, step *ExecutionStep, inputs map[ValueID]any, outputs map[ValueID]any) error {
	e.runCount++
	for _, outID := range step.Outputs {
		outputs[outID] = step.Outputs[0]
	}
	return nil
}

// eagerExecutor executes nodes directly without building an ExecutionPlan.
// It simulates eager (reference) execution: iterate nodes in insertion order
// and run each through the executor, wiring outputs to downstream inputs.
type eagerExecutor struct{}

func (e *eagerExecutor) ExecuteNode(ctx context.Context, g *Graph, n *Node, inputs map[ValueID]any, outputs map[ValueID]any, stepResults map[ValueID]any) error {
	// Build input map for this node.
	nodeInputs := make(map[ValueID]any)
	for _, in := range n.Inputs {
		val, ok := stepResults[in.ID]
		if !ok {
			val, ok = inputs[in.ID]
			if !ok {
				return fmt.Errorf("%w: eager node %d input %d not available", errs.ErrInvalidArgument, n.ID, in.ID)
			}
		}
		nodeInputs[in.ID] = val
	}
	nodeOutputs := make(map[ValueID]any)
	if err := benchExec.Execute(ctx, &ExecutionStep{ID: n.ID, Op: n.Op, Inputs: valueIDs(n.Inputs), Outputs: valueIDs(n.Outputs)}, nodeInputs, nodeOutputs); err != nil {
		return err
	}
	for _, out := range n.Outputs {
		if val, ok := nodeOutputs[out.ID]; ok {
			stepResults[out.ID] = val
			outputs[out.ID] = val
		}
	}
	return nil
}

var benchExec = &benchExecutor{}

// benchElementwiseGraph builds an elementwise chain: a+b -> c, c+d -> e, e*f -> g.
func benchElementwiseGraph(b *testing.B, size int) *Graph {
	g := NewGraph("bench-elemwise")
	inputs := make([]*Value, 4)
	for i := 0; i < 4; i++ {
		v, err := g.AddValue(dtype.Float32, []int64{int64(size), int64(size)})
		if err != nil {
			b.Fatalf("AddValue: %v", err)
		}
		inputs[i] = v
	}
	n1, _ := g.AddNode(OpAdd, inputs[0], inputs[1])
	n2, _ := g.AddNode(OpAdd, n1.Outputs[0], inputs[2])
	n3, _ := g.AddNode(OpMul, n2.Outputs[0], inputs[3])
	if _, err := g.AddNode(OpOutput, n3.Outputs[0]); err != nil {
		b.Fatalf("AddNode output: %v", err)
	}
	if err := AssignInferredOutputs(g); err != nil {
		b.Fatalf("AssignInferredOutputs: %v", err)
	}
	return g
}

// benchReductionGraph builds a reduction graph: sum over rows of a matrix.
func benchReductionGraph(b *testing.B, size int) *Graph {
	g := NewGraph("bench-reduction")
	in, err := g.AddValue(dtype.Float32, []int64{int64(size), int64(size)})
	if err != nil {
		b.Fatalf("AddValue: %v", err)
	}
	nSum, _ := g.AddNode(OpAdd, in, in) // proxy reduction-like elementwise op
	if _, err := g.AddNode(OpOutput, nSum.Outputs[0]); err != nil {
		b.Fatalf("AddNode output: %v", err)
	}
	if err := AssignInferredOutputs(g); err != nil {
		b.Fatalf("AssignInferredOutputs: %v", err)
	}
	return g
}

// benchMatMulGraph builds a matmul graph: A @ B -> C.
func benchMatMulGraph(b *testing.B, m, k, n int) *Graph {
	g := NewGraph("bench-matmul")
	a, err := g.AddValue(dtype.Float32, []int64{int64(m), int64(k)})
	if err != nil {
		b.Fatalf("AddValue a: %v", err)
	}
	bv, err := g.AddValue(dtype.Float32, []int64{int64(k), int64(n)})
	if err != nil {
		b.Fatalf("AddValue b: %v", err)
	}
	nMul, _ := g.AddNode(OpMatMul, a, bv)
	if _, err := g.AddNode(OpOutput, nMul.Outputs[0]); err != nil {
		b.Fatalf("AddNode output: %v", err)
	}
	if err := AssignInferredOutputs(g); err != nil {
		b.Fatalf("AssignInferredOutputs: %v", err)
	}
	return g
}

// benchNNGraph builds a small neural network graph: linear -> relu -> linear -> relu -> output.
func benchNNGraph(b *testing.B, inFeat, hidden, outFeat int) *Graph {
	g := NewGraph("bench-nn")
	x, err := g.AddValue(dtype.Float32, []int64{1, int64(inFeat)})
	if err != nil {
		b.Fatalf("AddValue x: %v", err)
	}
	w1, err := g.AddValue(dtype.Float32, []int64{int64(inFeat), int64(hidden)})
	if err != nil {
		b.Fatalf("AddValue w1: %v", err)
	}
	b1, err := g.AddValue(dtype.Float32, []int64{1, int64(hidden)})
	if err != nil {
		b.Fatalf("AddValue b1: %v", err)
	}
	nMul1, _ := g.AddNode(OpMatMul, x, w1)
	nAdd1, _ := g.AddNode(OpAdd, nMul1.Outputs[0], b1)
	nRelu1, _ := g.AddNode(OpRelu, nAdd1.Outputs[0])
	w2, err := g.AddValue(dtype.Float32, []int64{int64(hidden), int64(outFeat)})
	if err != nil {
		b.Fatalf("AddValue w2: %v", err)
	}
	b2, err := g.AddValue(dtype.Float32, []int64{1, int64(outFeat)})
	if err != nil {
		b.Fatalf("AddValue b2: %v", err)
	}
	nMul2, _ := g.AddNode(OpMatMul, nRelu1.Outputs[0], w2)
	nAdd2, _ := g.AddNode(OpAdd, nMul2.Outputs[0], b2)
	nRelu2, _ := g.AddNode(OpRelu, nAdd2.Outputs[0])
	if _, err := g.AddNode(OpOutput, nRelu2.Outputs[0]); err != nil {
		b.Fatalf("AddNode output: %v", err)
	}
	if err := AssignInferredOutputs(g); err != nil {
		b.Fatalf("AssignInferredOutputs: %v", err)
	}
	return g
}

// benchBranchGraph builds a graph with branching and reuse:
//
//	a + b -> c
//	a + b -> d  (reuses a, b; c and d are branch outputs)
//	c * d -> e
func benchBranchGraph(t *testing.B, size int) *Graph {
	g := NewGraph("bench-branch")
	a, _ := g.AddValue(dtype.Float32, []int64{int64(size), int64(size)})
	bv, _ := g.AddValue(dtype.Float32, []int64{int64(size), int64(size)})
	nAdd1, _ := g.AddNode(OpAdd, a, bv)
	nAdd2, _ := g.AddNode(OpAdd, a, bv) // reuses a, bv; separate branch
	nMul, _ := g.AddNode(OpMul, nAdd1.Outputs[0], nAdd2.Outputs[0])
	if _, err := g.AddNode(OpOutput, nMul.Outputs[0]); err != nil {
		t.Fatalf("AddNode output: %v", err)
	}
	if err := AssignInferredOutputs(g); err != nil {
		t.Fatalf("AssignInferredOutputs: %v", err)
	}
	return g
}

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
