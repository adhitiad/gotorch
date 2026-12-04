package compiler

import (
	"context"
	"fmt"
	"testing"

	"github.com/adhitiad/gotorch/src/dtype"
	"github.com/adhitiad/gotorch/src/errs"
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

// benchGraph builds a small linear graph: a + b -> c, c * d -> e, e -> relu(f).
// It returns the graph plus the placeholder values for execution input.
func benchGraph() (*Graph, *Value, *Value, *Value, *Value) {
	g := NewGraph("bench-graph")
	in1, _ := g.AddValue(dtype.Float32, []int64{4, 4})
	in2, _ := g.AddValue(dtype.Float32, []int64{4, 4})
	in3, _ := g.AddValue(dtype.Float32, []int64{4, 4})
	nAdd, _ := g.AddNode(OpAdd, in1, in2)
	nMul, _ := g.AddNode(OpMul, nAdd.Outputs[0], in3)
	nRelu, _ := g.AddNode(OpRelu, nMul.Outputs[0])
	nOut, _ := g.AddNode(OpOutput, nRelu.Outputs[0])
	_ = nOut
	if err := AssignInferredOutputs(g); err != nil {
		panic(err)
	}
	return g, in1, in2, in3, nRelu.Outputs[0]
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
// dtype/shape back onto graph values.
func BenchmarkAssignInferredOutputs(b *testing.B) {
	g, _, _, _, _ := benchGraph()
	b.ReportAllocs()
	samplePeak, reportPeak := benchPeakHeapBytes(b)
	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		if err := AssignInferredOutputs(g); err != nil {
			b.Fatalf("AssignInferredOutputs: %v", err)
		}
		samplePeak()
	}
	reportPeak()
}

// BenchmarkConstantFold measures the cost of constant folding only.
func BenchmarkConstantFold(b *testing.B) {
	g, _, _, _, _ := benchGraph()
	b.ReportAllocs()
	samplePeak, reportPeak := benchPeakHeapBytes(b)
	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		if err := ConstantFold(g); err != nil {
			b.Fatalf("ConstantFold: %v", err)
		}
		samplePeak()
	}
	reportPeak()
}

// BenchmarkEliminateDeadCode measures the cost of dead-code elimination only.
func BenchmarkEliminateDeadCode(b *testing.B) {
	g, _, _, _, _ := benchGraph()
	b.ReportAllocs()
	samplePeak, reportPeak := benchPeakHeapBytes(b)
	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		if err := EliminateDeadCode(g); err != nil {
			b.Fatalf("EliminateDeadCode: %v", err)
		}
		samplePeak()
	}
	reportPeak()
}

// BenchmarkFuseGraph measures the cost of operation fusion only.
func BenchmarkFuseGraph(b *testing.B) {
	g, _, _, _, _ := benchGraph()
	b.ReportAllocs()
	samplePeak, reportPeak := benchPeakHeapBytes(b)
	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		_, err := FuseGraph(g)
		if err != nil {
			b.Fatalf("FuseGraph: %v", err)
		}
		samplePeak()
	}
	reportPeak()
}

// BenchmarkFullCompilePipeline measures the cost of running the complete
// compile pipeline (infer, assign, fold, DCE, fuse, plan) as one unit.
func BenchmarkFullCompilePipeline(b *testing.B) {
	g, _, _, _, _ := benchGraph()
	b.ReportAllocs()
	samplePeak, reportPeak := benchPeakHeapBytes(b)
	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		if _, err := InferGraph(g); err != nil {
			b.Fatalf("InferGraph: %v", err)
		}
		if err := AssignInferredOutputs(g); err != nil {
			b.Fatalf("AssignInferredOutputs: %v", err)
		}
		if err := ConstantFold(g); err != nil {
			b.Fatalf("ConstantFold: %v", err)
		}
		if err := EliminateDeadCode(g); err != nil {
			b.Fatalf("EliminateDeadCode: %v", err)
		}
		if _, err := FuseGraph(g); err != nil {
			b.Fatalf("FuseGraph: %v", err)
		}
		if _, err := NewExecutionPlan(g, nil, 4); err != nil {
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

// BenchmarkEagerExecution measures eager (reference) execution: node-by-node
// without building an ExecutionPlan.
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

// BenchmarkCompiledExecution measures compiled execution: build plan once,
// execute many times (compile cost amortized).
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

// BenchmarkOptimizedExecution measures optimized execution: fusion + CSE
// applied before planning, then execute many times.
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

// BenchmarkFusionBenefitSmall measures node count reduction from fusion on a
// small graph (4 nodes).
func BenchmarkFusionBenefitSmall(b *testing.B) {
	g := benchElementwiseGraph(b, 16)
	before := g.Len()
	if _, err := FuseGraph(g); err != nil {
		b.Fatalf("FuseGraph: %v", err)
	}
	after := g.Len()
	b.ReportMetric(float64(before-after), "nodes-fused")
	_ = after
}

// BenchmarkFusionBenefitLarge measures node count reduction from fusion on a
// large graph (many chained elementwise ops).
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
	before := g.Len()
	if _, err := FuseGraph(g); err != nil {
		b.Fatalf("FuseGraph: %v", err)
	}
	after := g.Len()
	b.ReportMetric(float64(before-after), "nodes-fused")
	_ = after
}

// BenchmarkFusionOverhead measures the cost of running fusion itself (not
// execution benefit).
func BenchmarkFusionOverhead(b *testing.B) {
	g := benchElementwiseGraph(b, 64)
	b.ReportAllocs()
	samplePeak, reportPeak := benchPeakHeapBytes(b)
	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		g2, err := g.Clone()
		if err != nil {
			b.Fatalf("Clone: %v", err)
		}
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

// BenchmarkMemoryBranchAndReuse measures memory plan peak bytes for a graph
// with branching and tensor reuse.
func BenchmarkMemoryBranchAndReuse(b *testing.B) {
	g := benchBranchGraph(b, 128)
	plan, err := NewExecutionPlan(g, nil, 4)
	if err != nil {
		b.Fatalf("NewExecutionPlan: %v", err)
	}
	mp, err := NewMemoryPlan(g, plan)
	if err != nil {
		b.Fatalf("NewMemoryPlan: %v", err)
	}
	b.ReportMetric(float64(mp.PeakBytes()), "peak-bytes")
	b.ReportMetric(float64(mp.MaxAllocators()), "max-allocators")
	b.ReportMetric(float64(mp.TotalBytes()), "total-bytes")
	samplePeak, reportPeak := benchPeakHeapBytes(b)
	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		_ = mp.AllocatorID
		_ = mp.PeakBytes()
		samplePeak()
	}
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
