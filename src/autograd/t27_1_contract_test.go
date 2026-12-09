package autograd

import (
	"context"
	"errors"
	"testing"

	"github.com/adhitiad/gotorch/src/dtype"
	"github.com/adhitiad/gotorch/src/errs"
	"github.com/adhitiad/gotorch/src/tensor"
)

// T27.1: registrasi custom operation tanpa rule wajib (Backward) ditolak,
// dan Apply pada nama yang tidak terdaftar gagal eksplisit.
func TestT271RegisterOperationRejectsMissingBackward(t *testing.T) {
	tape := NewTape()
	defer tape.Close()
	copyBackward := func(_ context.Context, upstream *tensor.Tensor, _ []*tensor.Tensor, _ *tensor.Tensor) ([]*tensor.Tensor, error) {
		g, err := upstream.Copy()
		return []*tensor.Tensor{g}, err
	}

	if err := tape.RegisterOperation(Operation{Name: "no_backward"}); !errors.Is(err, errs.ErrInvalidArgument) {
		t.Fatalf("nil Backward register = %v, want ErrInvalidArgument", err)
	}
	if err := tape.RegisterOperation(Operation{Name: "", Backward: copyBackward}); !errors.Is(err, errs.ErrInvalidArgument) {
		t.Fatalf("empty name register = %v, want ErrInvalidArgument", err)
	}
	if err := tape.RegisterOperation(Operation{Name: " padded", Backward: copyBackward}); !errors.Is(err, errs.ErrInvalidArgument) {
		t.Fatalf("untrimmed name register = %v, want ErrInvalidArgument", err)
	}
	if err := tape.RegisterOperation(Operation{Name: "dup_op", Backward: copyBackward}); err != nil {
		t.Fatalf("valid register: %v", err)
	}
	if err := tape.RegisterOperation(Operation{Name: "dup_op", Backward: copyBackward}); !errors.Is(err, errs.ErrOperationAlreadyRegistered) {
		t.Fatalf("duplicate register = %v, want ErrOperationAlreadyRegistered", err)
	}

	xTensor := mustTensor(t, dtype.Float32, []float32{1})
	defer xTensor.Close()
	x, err := tape.NewVariable(xTensor, true)
	if err != nil {
		t.Fatal(err)
	}
	outTensor := mustTensor(t, dtype.Float32, []float32{1})
	defer outTensor.Close()
	if _, err := tape.Apply("missing_op", []*Variable{x}, outTensor); !errors.Is(err, errs.ErrUnsupportedOperation) {
		t.Fatalf("Apply unregistered = %v, want ErrUnsupportedOperation", err)
	}
}

// T27.1: node checkpointed dengan rule Recompute benar-benar me-recompute
// output untuk Backward; tanpa Recompute, Backward memakai output tersimpan.
func TestT271CheckpointRecomputeUsedAndFallback(t *testing.T) {
	// Backward grad = gradOutput * output (elementwise). Output tersimpan
	// adalah [6]; Recompute (bila ada) mengembalikan [2]. Gradien dengan
	// seed ones oleh karena itu membuktikan jalur mana yang dipakai.
	run := func(t *testing.T, withRecompute bool) float64 {
		t.Helper()
		tape := NewTape()
		defer tape.Close()
		op := Operation{
			Name: "t271_scale",
			Backward: func(_ context.Context, gradOutput *tensor.Tensor, _ []*tensor.Tensor, output *tensor.Tensor) ([]*tensor.Tensor, error) {
				g, err := multiplyNumberTensors(gradOutput, output)
				return []*tensor.Tensor{g}, err
			},
		}
		if withRecompute {
			op.Recompute = func(_ context.Context, _ []*tensor.Tensor) (*tensor.Tensor, error) {
				return numberTensor(dtype.Float32, []float64{2}, 1)
			}
		}
		if err := tape.RegisterOperation(op); err != nil {
			t.Fatal(err)
		}
		xTensor := mustTensor(t, dtype.Float32, []float32{2})
		x, err := tape.NewVariable(xTensor, true)
		_ = xTensor.Close()
		if err != nil {
			t.Fatal(err)
		}
		stored := mustTensor(t, dtype.Float32, []float32{6})
		y, err := tape.ApplyCheckpoint("t271_scale", []*Variable{x}, stored)
		_ = stored.Close()
		if err != nil {
			t.Fatal(err)
		}
		if err := tape.Backward(context.Background(), y); err != nil {
			t.Fatal(err)
		}
		grad, err := x.Grad()
		if err != nil {
			t.Fatal(err)
		}
		defer grad.Close()
		values, _, _, err := readNumbers(grad)
		if err != nil {
			t.Fatal(err)
		}
		return values[0]
	}

	t.Run("recompute_used", func(t *testing.T) {
		if got := run(t, true); got != 2 {
			t.Fatalf("grad with recompute = %v, want 2 (recomputed output)", got)
		}
	})
	t.Run("fallback_to_stored_output", func(t *testing.T) {
		if got := run(t, false); got != 6 {
			t.Fatalf("grad without recompute = %v, want 6 (stored output)", got)
		}
	})
}

// T27.1: HessianVectorProduct menolak vektor bershape salah dan graf tanpa
// rule graph-of-backward, masing-masing dengan error terdokumentasi.
func TestT271HessianVectorProductRejectsInvalidRequests(t *testing.T) {
	t.Run("wrong_shape_vector", func(t *testing.T) {
		leaf := higherOrderInput(t, []float64{0.3, -1.2, 0.7}, 3)
		tape := leaf.tape
		expVar, err := tape.Exp(leaf)
		if err != nil {
			t.Fatal(err)
		}
		loss, err := tape.Sum(expVar)
		if err != nil {
			t.Fatal(err)
		}
		vector, err := numberTensor(dtype.Float64, []float64{1, 2}, 2)
		if err != nil {
			t.Fatal(err)
		}
		defer vector.Close()
		if _, err := tape.HessianVectorProduct(context.Background(), loss, leaf, vector); !errors.Is(err, errs.ErrGradientShapeMismatch) {
			t.Fatalf("HVP wrong-shape vector = %v, want ErrGradientShapeMismatch", err)
		}
	})

	t.Run("unsupported_graph_operation", func(t *testing.T) {
		leaf := higherOrderInput(t, []float64{1, 2}, 2)
		tape := leaf.tape
		joined, err := tape.Concat([]*Variable{leaf, leaf}, 0)
		if err != nil {
			t.Fatal(err)
		}
		loss, err := tape.Sum(joined)
		if err != nil {
			t.Fatal(err)
		}
		vector, err := numberTensor(dtype.Float64, []float64{1, 1}, 2)
		if err != nil {
			t.Fatal(err)
		}
		defer vector.Close()
		if _, err := tape.HessianVectorProduct(context.Background(), loss, leaf, vector); !errors.Is(err, errs.ErrUnsupportedOperation) {
			t.Fatalf("HVP through concat = %v, want ErrUnsupportedOperation", err)
		}
	})
}
