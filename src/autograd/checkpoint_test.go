package autograd

import (
	"context"
	"testing"

	"github.com/adhitiad/gotorch/src/dtype"
	"github.com/adhitiad/gotorch/src/tensor"
)

func TestApplyCheckpointBackward(t *testing.T) {
	tape := NewTape()
	defer tape.Close()

	// x = [2, 3], w = [4, 5], y = x * w (mul), z = y + [1, 1] (add)
	x, err := tape.NewVariable(mustTensor(t, dtype.Float32, []float32{2, 3}), true)
	if err != nil {
		t.Fatalf("NewVariable x: %v", err)
	}
	w, err := tape.NewVariable(mustTensor(t, dtype.Float32, []float32{4, 5}), true)
	if err != nil {
		t.Fatalf("NewVariable w: %v", err)
	}

	// y = x * w via checkpointed mul.
	y, err := tape.ApplyCheckpoint("mul", []*Variable{x, w}, mustTensor(t, dtype.Float32, []float32{8, 15}))
	if err != nil {
		t.Fatalf("ApplyCheckpoint mul: %v", err)
	}

	// z = y + [1, 1] via add.
	one, err := tape.NewVariable(mustTensor(t, dtype.Float32, []float32{1, 1}), false)
	if err != nil {
		t.Fatalf("NewVariable one: %v", err)
	}
	z, err := tape.Add(y, one)
	if err != nil {
		t.Fatalf("Add: %v", err)
	}

	// Backward.
	if err := tape.Backward(context.Background(), z); err != nil {
		t.Fatalf("Backward: %v", err)
	}

	// dz/dy = [1, 1], dy/dx = w = [4, 5], dy/dw = x = [2, 3].
	// grad x = [1, 1] * [4, 5] = [4, 5].
	// grad w = [1, 1] * [2, 3] = [2, 3].
	gx, err := x.Grad()
	if err != nil {
		t.Fatalf("x.Grad: %v", err)
	}
	gvx, err := tensor.Read[float32](gx)
	gx.Close()
	if err != nil {
		t.Fatalf("read x grad: %v", err)
	}
	if len(gvx) != 2 || gvx[0] != 4 || gvx[1] != 5 {
		t.Fatalf("x grad = %v, want [4 5]", gvx)
	}

	gw, err := w.Grad()
	if err != nil {
		t.Fatalf("w.Grad: %v", err)
	}
	gvw, err := tensor.Read[float32](gw)
	gw.Close()
	if err != nil {
		t.Fatalf("read w grad: %v", err)
	}
	if len(gvw) != 2 || gvw[0] != 2 || gvw[1] != 3 {
		t.Fatalf("w grad = %v, want [2 3]", gvw)
	}
}

func TestApplyCheckpointValidation(t *testing.T) {
	tape := NewTape()
	defer tape.Close()

	x, err := tape.NewVariable(mustTensor(t, dtype.Float32, []float32{1, 2}), true)
	if err != nil {
		t.Fatalf("NewVariable: %v", err)
	}

	// Nil output.
	if _, err := tape.ApplyCheckpoint("mul", []*Variable{x}, nil); err == nil {
		t.Fatal("expected error for nil output")
	}

	// Empty inputs.
	out := mustTensor(t, dtype.Float32, []float32{1})
	if _, err := tape.ApplyCheckpoint("mul", nil, out); err == nil {
		t.Fatal("expected error for empty inputs")
	}
	out.Close()

	// Unknown operation.
	out = mustTensor(t, dtype.Float32, []float32{1})
	if _, err := tape.ApplyCheckpoint("unknown_op", []*Variable{x}, out); err == nil {
		t.Fatal("expected error for unknown operation")
	}
	out.Close()
}

func mustTensor(t *testing.T, d dtype.DType, vals []float32) *tensor.Tensor {
	t.Helper()
	ts, err := tensor.From[float32](vals, int64(len(vals)))
	if err != nil {
		t.Fatalf("tensor.From: %v", err)
	}
	if d != dtype.Float32 {
		ts.Close()
		t.Fatalf("only float32 supported in this helper, got %s", d)
	}
	return ts
}
