package compiler

import (
	"context"
	"testing"

	"runtime"

	"github.com/adhitiad/gotorch/src/dtype"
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
	// Ukuran plan dilaporkan terpisah (C6 T49.12); setelah loop karena
	// ResetTimer mengosongkan metrik yang didaftarkan sebelumnya.
	plan, err := NewExecutionPlan(g, nil, 4)
	if err != nil {
		b.Fatalf("NewExecutionPlan for size: %v", err)
	}
	b.ReportMetric(float64(len(plan.Steps())), "plan-steps")
	b.ReportMetric(float64(estimatePlanBytes(plan)), "plan-bytes-est")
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
