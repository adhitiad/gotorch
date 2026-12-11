package autograd

import (
	"context"
	"errors"
	"testing"

	"github.com/adhitiad/gotorch/src/errs"
	"github.com/adhitiad/gotorch/src/tensor"
)

// TestReluBackwardShapeMismatchNoPanic mempin bug-hunt B4: Apply
// dengan output yang bentuknya menyimpang dari input adalah
// kesalahan pemanggil yang harus menghasilkan error gradien,
// bukan panic index di dalam reluBackward.
func TestReluBackwardShapeMismatchNoPanic(t *testing.T) {
	tape := NewTape()
	defer tape.Close()
	xv, _ := tensor.From([]float64{-1, 2}, 2)
	defer xv.Close()
	x, _ := tape.NewVariable(xv, true)
	outv, _ := tensor.From([]float64{0, 2, 9}, 3)
	defer outv.Close()
	applied, err := tape.Apply("relu", []*Variable{x}, outv)
	if err != nil {
		t.Fatalf("Apply relu mismatch: %v", err)
	}
	if err := tape.Backward(context.Background(), applied); !errors.Is(err, errs.ErrGradientShapeMismatch) {
		t.Fatalf("Backward relu mismatch: %v, want ErrGradientShapeMismatch", err)
	}
}

// TestReluForwardShapeMismatchNoPanic mempin sisi JVP B4: tangent
// sepanjang input (3) dengan output menyimpang lebih pendek (2)
// harus error, bukan panic di reluForward.
func TestReluForwardShapeMismatchNoPanic(t *testing.T) {
	tape := NewTape()
	defer tape.Close()
	xv, _ := tensor.From([]float64{-1, 2, 3}, 3)
	defer xv.Close()
	x, _ := tape.NewVariable(xv, true)
	outv, _ := tensor.From([]float64{0, 2}, 2)
	defer outv.Close()
	applied, err := tape.Apply("relu", []*Variable{x}, outv)
	if err != nil {
		t.Fatalf("Apply relu mismatch: %v", err)
	}
	seed, _ := tensor.From([]float64{1, 1, 1}, 3)
	defer seed.Close()
	if _, err := tape.JVP(context.Background(), applied, map[*Variable]*tensor.Tensor{x: seed}); !errors.Is(err, errs.ErrGradientShapeMismatch) {
		t.Fatalf("JVP relu mismatch: %v, want ErrGradientShapeMismatch", err)
	}
}
