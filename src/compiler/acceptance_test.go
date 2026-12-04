package compiler

import (
	"context"
	"errors"
	"testing"

	"github.com/adhitiad/gotorch/src/dtype"
	"github.com/adhitiad/gotorch/src/errs"
	"github.com/adhitiad/gotorch/src/tensor"
)

func TestAcceptanceModelCompiledAndExecutedEndToEnd(t *testing.T) {
	// Tiny MLP-like forward graph: relu(x @ w1 + b1) @ w2
	g := NewGraph("mlp-e2e")
	x, _ := g.AddValue(dtype.Float32, []int64{1, 2})
	w1, _ := g.AddValue(dtype.Float32, []int64{2, 2})
	b1, _ := g.AddValue(dtype.Float32, []int64{1, 2})
	w2, _ := g.AddValue(dtype.Float32, []int64{2, 1})

	mm1, _ := g.AddNode(OpMatMul, x, w1)
	add1, _ := g.AddNode(OpAdd, mm1.Outputs[0], b1)
	rl, _ := g.AddNode(OpRelu, add1.Outputs[0])
	mm2, _ := g.AddNode(OpMatMul, rl.Outputs[0], w2)
	outN, _ := g.AddNode(OpOutput, mm2.Outputs[0])
	_ = outN
	if err := AssignInferredOutputs(g); err != nil {
		t.Fatalf("AssignInferredOutputs: %v", err)
	}

	xv, _ := tensor.From[float32]([]float32{1, -1}, 1, 2)
	w1v, _ := tensor.From[float32]([]float32{1, 2, 3, 4}, 2, 2)
	b1v, _ := tensor.From[float32]([]float32{0.5, -1}, 1, 2)
	w2v, _ := tensor.From[float32]([]float32{1, 2}, 2, 1)
	defer xv.Close()
	defer w1v.Close()
	defer b1v.Close()
	defer w2v.Close()

	inputs := map[ValueID]any{x.ID: xv, w1.ID: w1v, b1.ID: b1v, w2.ID: w2v}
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

func TestAcceptanceUnsupportedOperatorDetectedExplicitly(t *testing.T) {
	g := NewGraph("unsupported-op")
	in, _ := g.AddValue(dtype.Float32, []int64{2})
	// OpType unknown tidak ada di registry inferensi/lowering.
	n, err := g.AddNode(OpType("unknown_op"), in)
	if err != nil {
		t.Fatalf("AddNode: %v", err)
	}
	if _, err := g.AddNode(OpOutput, n.Outputs[0]); err != nil {
		t.Fatalf("AddNode output: %v", err)
	}
	_, err = LowerGraph(g, NewKernelSelector(nil), 1)
	if err == nil {
		t.Fatal("expected explicit error for unsupported operator")
	}
	if !errors.Is(err, errs.ErrInvalidArgument) && !errors.Is(err, errs.ErrUnsupportedOperation) && !errors.Is(err, errs.ErrUnsupportedBackend) {
		t.Fatalf("expected explicit unsupported/invalid error, got: %v", err)
	}
}
