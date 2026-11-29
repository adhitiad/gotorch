package compiler

import (
	"context"
	"testing"

	"github.com/adhitiad/gotorch/src/dtype"
)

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
	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		_, err := NewExecutionPlan(g, nil, 4)
		if err != nil {
			b.Fatalf("NewExecutionPlan: %v", err)
		}
	}
}

// BenchmarkInferGraph measures the cost of dtype/shape inference only.
func BenchmarkInferGraph(b *testing.B) {
	g, _, _, _, _ := benchGraph()
	b.ReportAllocs()
	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		_, err := InferGraph(g)
		if err != nil {
			b.Fatalf("InferGraph: %v", err)
		}
	}
}

// BenchmarkAssignInferredOutputs measures the cost of assigning inferred
// dtype/shape back onto graph values.
func BenchmarkAssignInferredOutputs(b *testing.B) {
	g, _, _, _, _ := benchGraph()
	b.ReportAllocs()
	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		if err := AssignInferredOutputs(g); err != nil {
			b.Fatalf("AssignInferredOutputs: %v", err)
		}
	}
}

// BenchmarkConstantFold measures the cost of constant folding only.
func BenchmarkConstantFold(b *testing.B) {
	g, _, _, _, _ := benchGraph()
	b.ReportAllocs()
	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		if err := ConstantFold(g); err != nil {
			b.Fatalf("ConstantFold: %v", err)
		}
	}
}

// BenchmarkEliminateDeadCode measures the cost of dead-code elimination only.
func BenchmarkEliminateDeadCode(b *testing.B) {
	g, _, _, _, _ := benchGraph()
	b.ReportAllocs()
	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		if err := EliminateDeadCode(g); err != nil {
			b.Fatalf("EliminateDeadCode: %v", err)
		}
	}
}

// BenchmarkFuseGraph measures the cost of operation fusion only.
func BenchmarkFuseGraph(b *testing.B) {
	g, _, _, _, _ := benchGraph()
	b.ReportAllocs()
	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		_, err := FuseGraph(g)
		if err != nil {
			b.Fatalf("FuseGraph: %v", err)
		}
	}
}

// BenchmarkFullCompilePipeline measures the cost of running the complete
// compile pipeline (infer, assign, fold, DCE, fuse, plan) as one unit.
func BenchmarkFullCompilePipeline(b *testing.B) {
	g, _, _, _, _ := benchGraph()
	b.ReportAllocs()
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
	}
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
	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		if err := engine.Run(context.Background(), nil); err != nil {
			b.Fatalf("engine.Run: %v", err)
		}
	}
}

// BenchmarkCompileAndExecute measures combined compile + execute cost for
// comparison against the separate benchmarks above.
func BenchmarkCompileAndExecute(b *testing.B) {
	g, in1, in2, in3, _ := benchGraph()
	exec := &benchExecutor{}

	b.ReportAllocs()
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
	}
}
