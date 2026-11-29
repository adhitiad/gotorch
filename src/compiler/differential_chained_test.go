package compiler

import (
	"context"
	"testing"

	"github.com/adhitiad/gotorch/src/dtype"
	"github.com/adhitiad/gotorch/src/tensor"
)

// TestDifferentialCompiledVsEagerChained compares compiled graph execution
// against an eager reference for a chained computation: (a + b) * c -> relu.
func TestDifferentialCompiledVsEagerChained(t *testing.T) {
	g := NewGraph("diff-chained")
	in1, _ := g.AddValue(dtype.Float32, []int64{2, 2})
	in2, _ := g.AddValue(dtype.Float32, []int64{2, 2})
	in3, _ := g.AddValue(dtype.Float32, []int64{2, 2})
	nAdd, _ := g.AddNode(OpAdd, in1, in2)
	nMul, _ := g.AddNode(OpMul, nAdd.Outputs[0], in3)
	nRelu, _ := g.AddNode(OpRelu, nMul.Outputs[0])
	nOut, _ := g.AddNode(OpOutput, nRelu.Outputs[0])

	if err := AssignInferredOutputs(g); err != nil {
		t.Fatalf("AssignInferredOutputs: %v", err)
	}

	a := []float32{1, 2, 3, 4}
	b := []float32{5, 6, 7, 8}
	c := []float32{-1, -2, -3, -4}

	tA, err := tensor.From[float32](a, 2, 2)
	if err != nil {
		t.Fatalf("tensor.From a: %v", err)
	}
	tB, err := tensor.From[float32](b, 2, 2)
	if err != nil {
		t.Fatalf("tensor.From b: %v", err)
	}
	tC, err := tensor.From[float32](c, 2, 2)
	if err != nil {
		t.Fatalf("tensor.From c: %v", err)
	}

	plan, err := NewExecutionPlan(g, nil, 1)
	if err != nil {
		t.Fatalf("NewExecutionPlan: %v", err)
	}
	exec := newReferenceExecutor()
	engine := NewExecutionEngine(plan, exec)
	engine.SetInputValue(in1.ID, tA)
	engine.SetInputValue(in2.ID, tB)
	engine.SetInputValue(in3.ID, tC)
	if err := engine.Run(context.Background(), nil); err != nil {
		t.Fatalf("engine.Run: %v", err)
	}

	addResult := eagerAdd(a, b)
	mulResult := eagerMul(addResult, c)
	reluResult := eagerRelu(mulResult)
	tEager, err := tensor.From[float32](reluResult, 2, 2)
	if err != nil {
		t.Fatalf("tensor.From eager: %v", err)
	}

	compiledTensor, ok := exec.Output(nOut.Outputs[0].ID)
	if !ok {
		t.Fatal("compiled output tensor not found")
	}

	if !compareTensors(t, compiledTensor, tEager, "chained") {
		t.Fatal("compiled vs eager mismatch")
	}

	closeAll(t, tA, tB, tC, tEager, compiledTensor)
}
