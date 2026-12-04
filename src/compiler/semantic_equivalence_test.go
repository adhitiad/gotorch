package compiler

import (
	"context"
	"math"
	"testing"

	"github.com/adhitiad/gotorch/src/dtype"
	"github.com/adhitiad/gotorch/src/tensor"
)

func assertTensorClose(t *testing.T, got, want *tensor.Tensor, tol float64) {
	t.Helper()
	gv, err := tensor.Read[float32](got)
	if err != nil {
		t.Fatalf("read got: %v", err)
	}
	wv, err := tensor.Read[float32](want)
	if err != nil {
		t.Fatalf("read want: %v", err)
	}
	if len(gv) != len(wv) {
		t.Fatalf("len got=%d want=%d", len(gv), len(wv))
	}
	for i := range gv {
		diff := math.Abs(float64(gv[i] - wv[i]))
		if diff > tol {
			t.Fatalf("index %d: got=%v want=%v diff=%v", i, gv[i], wv[i], diff)
		}
	}
}

func firstOutputTensor(t *testing.T, outs map[ValueID]*tensor.Tensor) *tensor.Tensor {
	t.Helper()
	for _, v := range outs {
		return v
	}
	t.Fatal("no output tensor")
	return nil
}

func TestSemanticEquivalenceAddRelu(t *testing.T) {
	g, in1, in2, _ := buildAddReluGraph(t)
	a, _ := tensor.From[float32]([]float32{-1, 2, -3, 4}, 2, 2)
	b, _ := tensor.From[float32]([]float32{1, -5, 3, 0}, 2, 2)
	defer a.Close()
	defer b.Close()
	inputs := map[ValueID]any{in1: a, in2: b}
	compiled, err := RunCPU(context.Background(), g, inputs)
	if err != nil {
		t.Fatalf("RunCPU: %v", err)
	}
	eager, err := RunEager(context.Background(), g, inputs)
	if err != nil {
		t.Fatalf("RunEager: %v", err)
	}
	assertTensorClose(t, firstOutputTensor(t, compiled), firstOutputTensor(t, eager), 1e-5)
}

func TestSemanticEquivalenceMatMulRelu(t *testing.T) {
	g := NewGraph("eq-matmul-relu")
	x, _ := g.AddValue(dtype.Float32, []int64{2, 3})
	w, _ := g.AddValue(dtype.Float32, []int64{3, 2})
	mm, _ := g.AddNode(OpMatMul, x, w)
	rl, _ := g.AddNode(OpRelu, mm.Outputs[0])
	outN, _ := g.AddNode(OpOutput, rl.Outputs[0])
	_ = outN
	if err := AssignInferredOutputs(g); err != nil {
		t.Fatalf("AssignInferredOutputs: %v", err)
	}
	xv, _ := tensor.From[float32]([]float32{1, -2, 3, -4, 5, -6}, 2, 3)
	wv, _ := tensor.From[float32]([]float32{1, 0, 0, 1, -1, 2}, 3, 2)
	defer xv.Close()
	defer wv.Close()
	inputs := map[ValueID]any{x.ID: xv, w.ID: wv}
	compiled, err := RunCPU(context.Background(), g, inputs)
	if err != nil {
		t.Fatalf("RunCPU: %v", err)
	}
	eager, err := RunEager(context.Background(), g, inputs)
	if err != nil {
		t.Fatalf("RunEager: %v", err)
	}
	assertTensorClose(t, firstOutputTensor(t, compiled), firstOutputTensor(t, eager), 1e-5)
}

func TestSemanticEquivalenceConstantFoldedPipeline(t *testing.T) {
	g := NewGraph("eq-const-fold")
	a, _ := g.AddValue(dtype.Float32, []int64{2, 2})
	b, _ := g.AddValue(dtype.Float32, []int64{2, 2})
	if err := g.SetConstantValue(a.ID, []float64{1, 2, 3, 4}); err != nil {
		t.Fatalf("SetConstantValue: %v", err)
	}
	if err := g.SetConstantValue(b.ID, []float64{10, 20, 30, 40}); err != nil {
		t.Fatalf("SetConstantValue: %v", err)
	}
	addN, _ := g.AddNode(OpAdd, a, b)
	outN, _ := g.AddNode(OpOutput, addN.Outputs[0])
	_ = outN
	if err := AssignInferredOutputs(g); err != nil {
		t.Fatalf("AssignInferredOutputs: %v", err)
	}
	compiled, err := RunCPU(context.Background(), g, nil)
	if err != nil {
		t.Fatalf("RunCPU: %v", err)
	}
	eager, err := RunEager(context.Background(), g, nil)
	if err != nil {
		t.Fatalf("RunEager: %v", err)
	}
	assertTensorClose(t, firstOutputTensor(t, compiled), firstOutputTensor(t, eager), 1e-5)
}
