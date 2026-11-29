package compiler

import (
	"context"
	"testing"

	"github.com/adhitiad/gotorch/src/dtype"
	"github.com/adhitiad/gotorch/src/tensor"
)

// TestDifferentialCompiledVsEagerFusedGraph compares compiled graph execution
// against an eager reference after fusion has been applied, verifying that
// fusion does not change numerical results.
func TestDifferentialCompiledVsEagerFusedGraph(t *testing.T) {
	g := NewGraph("diff-fused")
	in1, _ := g.AddValue(dtype.Float32, []int64{2, 2})
	in2, _ := g.AddValue(dtype.Float32, []int64{2, 2})
	nAdd, _ := g.AddNode(OpAdd, in1, in2)
	nRelu, _ := g.AddNode(OpRelu, nAdd.Outputs[0])
	_, _ = g.AddNode(OpOutput, nRelu.Outputs[0])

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

	_, err = FuseGraph(g)
	if err != nil {
		t.Fatalf("FuseGraph: %v", err)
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

	var outValID ValueID
	for _, n := range g.Nodes() {
		if n.Op == OpOutput {
			outValID = n.Outputs[0].ID
			break
		}
	}
	if outValID == 0 {
		t.Fatal("no output node found after fusion")
	}

	compiledTensor, ok := exec.Output(outValID)
	if !ok {
		t.Fatal("compiled output tensor not found after fusion")
	}

	if !compareTensors(t, compiledTensor, tEager, "fused add-relu") {
		t.Fatal("compiled vs eager mismatch after fusion")
	}

	closeAll(t, tA, tB, tEager, compiledTensor)
}
