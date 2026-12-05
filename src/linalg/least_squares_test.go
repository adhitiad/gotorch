package linalg

import (
	"errors"
	"math"
	"testing"

	"github.com/adhitiad/gotorch/src/errs"
	"github.com/adhitiad/gotorch/src/tensor"
)

func TestLeastSquaresExactLine(t *testing.T) {
	// Titik (0,1), (1,3), (2,5) persis mengikuti y = 2x + 1.
	a, err := tensor.From([]float64{0, 1, 1, 1, 2, 1}, 3, 2)
	if err != nil {
		t.Fatal(err)
	}
	defer a.Close()
	b, err := tensor.From([]float64{1, 3, 5}, 3)
	if err != nil {
		t.Fatal(err)
	}
	defer b.Close()
	x, err := LeastSquares(a, b)
	if err != nil {
		t.Fatal(err)
	}
	defer x.Close()
	xv, dims := readAsFloat64(t, x)
	if dims[0] != 2 {
		t.Fatalf("solution dims = %v, want [2]", dims)
	}
	requireMaxDiff(t, "line fit", xv, []float64{2, 1}, 1e-12)
}

func TestLeastSquaresMatrixRHSAndResidual(t *testing.T) {
	// Sistem overdetermined tak konsisten; solusi harus memenuhi normal equations.
	a, err := tensor.From([]float64{1, 0, 1, 1, 1, 2, 1, 3}, 4, 2)
	if err != nil {
		t.Fatal(err)
	}
	defer a.Close()
	bv := []float64{1, 2, 2, 4, 2, 5, 4, 1}
	b, err := tensor.From(bv, 4, 2)
	if err != nil {
		t.Fatal(err)
	}
	defer b.Close()
	x, err := LeastSquares(a, b)
	if err != nil {
		t.Fatal(err)
	}
	defer x.Close()
	xv, dims := readAsFloat64(t, x)
	if dims[0] != 2 || dims[1] != 2 {
		t.Fatalf("solution dims = %v, want [2 2]", dims)
	}
	av := []float64{1, 0, 1, 1, 1, 2, 1, 3}
	residual := make([]float64, 8)
	ax := denseMatMul(av, 4, 2, xv, 2)
	for i := range residual {
		residual[i] = ax[i] - bv[i]
	}
	atResidual := denseMatMul(transposeDense(av, 4, 2), 2, 4, residual, 2)
	requireMaxDiff(t, "A^T(Ax-b) = 0", atResidual, []float64{0, 0, 0, 0}, 1e-10)
}

func TestLeastSquaresRankDeficientMinimumNorm(t *testing.T) {
	a, err := tensor.From([]float64{1, 1, 1, 1, 1, 1}, 3, 2)
	if err != nil {
		t.Fatal(err)
	}
	defer a.Close()
	b, err := tensor.From([]float64{2, 2, 2}, 3)
	if err != nil {
		t.Fatal(err)
	}
	defer b.Close()
	x, err := LeastSquares(a, b)
	if err != nil {
		t.Fatal(err)
	}
	defer x.Close()
	xv, _ := readAsFloat64(t, x)
	// Semua solusi x1+x2=2 valid; solusi minimum-norm adalah [1,1].
	requireMaxDiff(t, "minimum norm", xv, []float64{1, 1}, 1e-10)
}

func TestLeastSquaresFloat32(t *testing.T) {
	a, err := tensor.From([]float32{0, 1, 1, 1, 2, 1}, 3, 2)
	if err != nil {
		t.Fatal(err)
	}
	defer a.Close()
	b, err := tensor.From([]float32{1, 3, 5}, 3)
	if err != nil {
		t.Fatal(err)
	}
	defer b.Close()
	x, err := LeastSquares(a, b)
	if err != nil {
		t.Fatal(err)
	}
	defer x.Close()
	xv, _ := readAsFloat64(t, x)
	requireMaxDiff(t, "float32 line fit", xv, []float64{2, 1}, 1e-4)
}

func TestLeastSquaresErrors(t *testing.T) {
	a, err := tensor.From([]float64{1, 0, 0, 1}, 2, 2)
	if err != nil {
		t.Fatal(err)
	}
	defer a.Close()
	bad, err := tensor.From([]float64{1, 2, 3}, 3)
	if err != nil {
		t.Fatal(err)
	}
	defer bad.Close()
	if _, err := LeastSquares(a, bad); !errors.Is(err, errs.ErrInvalidShape) {
		t.Fatalf("dimension mismatch = %v, want ErrInvalidShape", err)
	}
	nonFinite, err := tensor.From([]float64{math.NaN(), 0, 0, 1}, 2, 2)
	if err != nil {
		t.Fatal(err)
	}
	defer nonFinite.Close()
	rhs, err := tensor.From([]float64{1, 2}, 2)
	if err != nil {
		t.Fatal(err)
	}
	defer rhs.Close()
	if _, err := LeastSquares(nonFinite, rhs); !errors.Is(err, errs.ErrInvalidArgument) {
		t.Fatalf("non-finite = %v, want ErrInvalidArgument", err)
	}
}
