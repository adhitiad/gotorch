package linalg

import (
	"errors"
	"math"
	"testing"

	"github.com/adhitiad/gotorch/src/errs"
	"github.com/adhitiad/gotorch/src/tensor"
)

func checkEigenResult(t *testing.T, values, vectors *tensor.Tensor, n int, original []float64) {
	t.Helper()
	vals, valDims := readAsFloat64(t, values)
	vecs, vecDims := readAsFloat64(t, vectors)
	if valDims[0] != int64(n) || vecDims[0] != int64(n) || vecDims[1] != int64(n) {
		t.Fatalf("unexpected eigen shapes values%v vectors%v", valDims, vecDims)
	}
	for i := 1; i < n; i++ {
		if vals[i] < vals[i-1] {
			t.Fatalf("eigenvalues not sorted ascending: %v", vals)
		}
	}
	vtv := denseMatMul(transposeDense(vecs, n, n), n, n, vecs, n)
	requireMaxDiff(t, "V^T V = I", vtv, identityDense(n), 1e-9)
	av := denseMatMul(original, n, n, vecs, n)
	scaled := denseDiagScale(vecs, n, n, vals)
	requireRelative(t, "A*V = V*diag(values)", av, scaled, 1e-9)
}

func TestEigenKnownValues(t *testing.T) {
	a, err := tensor.From([]float64{2, 1, 1, 2}, 2, 2)
	if err != nil {
		t.Fatal(err)
	}
	defer a.Close()
	values, vectors, err := Eigen(a)
	if err != nil {
		t.Fatal(err)
	}
	defer values.Close()
	defer vectors.Close()
	vals, _ := readAsFloat64(t, values)
	requireMaxDiff(t, "2x2 eigenvalues", vals, []float64{1, 3}, 1e-12)
	checkEigenResult(t, values, vectors, 2, []float64{2, 1, 1, 2})

	diagonal, err := tensor.From([]float64{3, 0, 0, 0, 1, 0, 0, 0, 2}, 3, 3)
	if err != nil {
		t.Fatal(err)
	}
	defer diagonal.Close()
	dv, dvec, err := Eigen(diagonal)
	if err != nil {
		t.Fatal(err)
	}
	defer dv.Close()
	defer dvec.Close()
	dvals, _ := readAsFloat64(t, dv)
	requireMaxDiff(t, "diagonal eigenvalues", dvals, []float64{1, 2, 3}, 1e-12)
}

func TestEigenHilbertResidual(t *testing.T) {
	const n = 4
	a, err := tensor.From(hilbertDense(n), n, n)
	if err != nil {
		t.Fatal(err)
	}
	defer a.Close()
	values, vectors, err := Eigen(a)
	if err != nil {
		t.Fatal(err)
	}
	defer values.Close()
	defer vectors.Close()
	checkEigenResult(t, values, vectors, n, hilbertDense(n))
}

func TestEigenErrors(t *testing.T) {
	nonSymmetric, err := tensor.From([]float64{0, 1, -1, 0}, 2, 2)
	if err != nil {
		t.Fatal(err)
	}
	defer nonSymmetric.Close()
	if _, _, err := Eigen(nonSymmetric); !errors.Is(err, errs.ErrUnsupportedOperation) {
		t.Fatalf("non-symmetric eigen error = %v, want ErrUnsupportedOperation", err)
	}
	nonSquare, err := tensor.From([]float64{1, 2, 3, 4, 5, 6}, 2, 3)
	if err != nil {
		t.Fatal(err)
	}
	defer nonSquare.Close()
	if _, _, err := Eigen(nonSquare); !errors.Is(err, errs.ErrInvalidShape) {
		t.Fatalf("non-square eigen error = %v, want ErrInvalidShape", err)
	}
	nonFinite, err := tensor.From([]float64{1, math.NaN(), math.NaN(), 1}, 2, 2)
	if err != nil {
		t.Fatal(err)
	}
	defer nonFinite.Close()
	if _, _, err := Eigen(nonFinite); !errors.Is(err, errs.ErrInvalidArgument) {
		t.Fatalf("non-finite eigen error = %v, want ErrInvalidArgument", err)
	}
}
