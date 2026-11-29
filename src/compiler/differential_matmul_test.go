package compiler

import (
	"context"
	"testing"

	"github.com/adhitiad/gotorch/src/dtype"
	"github.com/adhitiad/gotorch/src/tensor"
)

// TestDifferentialCompiledVsEagerMatMul compares compiled graph execution
// against an eager reference for a matmul computation.
func TestDifferentialCompiledVsEagerMatMul(t *testing.T) {
	g := NewGraph("diff-matmul")
	inA, _ := g.AddValue(dtype.Float32, []int64{2, 3})
	inB, _ := g.AddValue(dtype.Float32, []int64{3, 2})
	nMatMul, _ := g.AddNode(OpMatMul, inA, inB)
	nOut, _ := g.AddNode(OpOutput, nMatMul.Outputs[0])

	if err := AssignInferredOutputs(g); err != nil {
		t.Fatalf("AssignInferredOutputs: %v", err)
	}

	a := []float32{1, 2, 3, 4, 5, 6}    // 2x3
	b := []float32{7, 8, 9, 10, 11, 12} // 3x2

	tA, err := tensor.From[float32](a, 2, 3)
	if err != nil {
		t.Fatalf("tensor.From a: %v", err)
	}
	tB, err := tensor.From[float32](b, 3, 2)
	if err != nil {
		t.Fatalf("tensor.From b: %v", err)
	}

	plan, err := NewExecutionPlan(g, nil, 1)
	if err != nil {
		t.Fatalf("NewExecutionPlan: %v", err)
	}
	exec := newReferenceExecutor()
	engine := NewExecutionEngine(plan, exec)
	engine.SetInputValue(inA.ID, tA)
	engine.SetInputValue(inB.ID, tB)
	if err := engine.Run(context.Background(), nil); err != nil {
		t.Fatalf("engine.Run: %v", err)
	}

	eagerResult := eagerMatMul(a, b, 2, 3, 2)
	tEager, err := tensor.From[float32](eagerResult, 2, 2)
	if err != nil {
		t.Fatalf("tensor.From eager: %v", err)
	}

	compiledTensor, ok := exec.Output(nOut.Outputs[0].ID)
	if !ok {
		t.Fatal("compiled output tensor not found")
	}

	if !compareTensors(t, compiledTensor, tEager, "matmul") {
		t.Fatal("compiled vs eager mismatch")
	}

	closeAll(t, tA, tB, tEager, compiledTensor)
}
