package compiler

import (
	"context"
	"testing"

	"github.com/adhitiad/gotorch/src/dtype"
	"github.com/adhitiad/gotorch/src/tensor"
)

// TestDifferentialCompiledVsEagerAddRelu compares compiled graph execution
// (ExecutionEngine + referenceExecutor) against an eager reference for an
// add-then-relu computation.
func TestDifferentialCompiledVsEagerAddRelu(t *testing.T) {
	g := NewGraph("diff-add-relu")
	in1, _ := g.AddValue(dtype.Float32, []int64{2, 2})
	in2, _ := g.AddValue(dtype.Float32, []int64{2, 2})
	nAdd, _ := g.AddNode(OpAdd, in1, in2)
	nRelu, _ := g.AddNode(OpRelu, nAdd.Outputs[0])
	nOut, _ := g.AddNode(OpOutput, nRelu.Outputs[0])

	if err := AssignInferredOutputs(g); err != nil {
		t.Fatalf("AssignInferredOutputs: %v", err)
	}

	a := []float32{1.0, -2.0, 3.0, -4.0}
	b := []float32{5.0, 6.0, -7.0, 8.0}

	tA, err := tensor.From[float32](a, 2, 2)
	if err != nil {
		t.Fatalf("tensor.From a: %v", err)
	}
	tB, err := tensor.From[float32](b, 2, 2)
	if err != nil {
		t.Fatalf("tensor.From b: %v", err)
	}

	plan, err := NewExecutionPlan(g, nil, 1)
	if err != nil {
		t.Fatalf("NewExecutionPlan: %v", err)
	}
	exec := newReferenceExecutor()
	engine := NewExecutionEngine(plan, exec)
	engine.SetInputValue(in1.ID, tA)
	engine.SetInputValue(in2.ID, tB)
	if err := engine.Run(context.Background(), nil); err != nil {
		t.Fatalf("engine.Run: %v", err)
	}

	addResult := eagerAdd(a, b)
	reluResult := eagerRelu(addResult)
	tEager, err := tensor.From[float32](reluResult, 2, 2)
	if err != nil {
		t.Fatalf("tensor.From eager: %v", err)
	}

	compiledTensor, ok := exec.Output(nOut.Outputs[0].ID)
	if !ok {
		t.Fatal("compiled output tensor not found")
	}

	if !compareTensors(t, compiledTensor, tEager, "add-relu") {
		t.Fatal("compiled vs eager mismatch")
	}

	closeAll(t, tA, tB, tEager, compiledTensor)
}
