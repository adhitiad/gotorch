package compiler

import (
	"context"
	"testing"

	"github.com/adhitiad/gotorch/src/dtype"
	"github.com/adhitiad/gotorch/src/tensor"
)

// TestDifferentialCompiledVsEagerWithConstant compares compiled graph
// execution against an eager reference when a graph input has a constant value.
func TestDifferentialCompiledVsEagerWithConstant(t *testing.T) {
	g := NewGraph("diff-constant")
	in1, _ := g.AddValue(dtype.Float32, []int64{2, 2})
	in2, _ := g.AddValue(dtype.Float32, []int64{2, 2})
	nAdd, _ := g.AddNode(OpAdd, in1, in2)
	nOut, _ := g.AddNode(OpOutput, nAdd.Outputs[0])

	if err := AssignInferredOutputs(g); err != nil {
		t.Fatalf("AssignInferredOutputs: %v", err)
	}

	constVal := []float32{10, 20, 30, 40}
	if err := g.SetConstantValue(in1.ID, []float64{10, 20, 30, 40}); err != nil {
		t.Fatalf("SetConstantValue: %v", err)
	}

	b := []float32{1, 2, 3, 4}
	tB, err := tensor.From[float32](b, 2, 2)
	if err != nil {
		t.Fatalf("tensor.From b: %v", err)
	}

	tConst, err := tensor.From[float32](constVal, 2, 2)
	if err != nil {
		t.Fatalf("tensor.From const: %v", err)
	}

	plan, err := NewExecutionPlan(g, nil, 1)
	if err != nil {
		t.Fatalf("NewExecutionPlan: %v", err)
	}
	exec := newReferenceExecutor()
	engine := NewExecutionEngine(plan, exec)
	engine.SetInputValue(in1.ID, tConst)
	engine.SetInputValue(in2.ID, tB)
	if err := engine.Run(context.Background(), nil); err != nil {
		t.Fatalf("engine.Run: %v", err)
	}

	eagerResult := eagerAdd(constVal, b)
	tEager, err := tensor.From[float32](eagerResult, 2, 2)
	if err != nil {
		t.Fatalf("tensor.From eager: %v", err)
	}

	compiledTensor, ok := exec.Output(nOut.Outputs[0].ID)
	if !ok {
		t.Fatal("compiled output tensor not found")
	}

	if !compareTensors(t, compiledTensor, tEager, "constant") {
		t.Fatal("compiled vs eager mismatch")
	}

	closeAll(t, tConst, tB, tEager, compiledTensor)
}
