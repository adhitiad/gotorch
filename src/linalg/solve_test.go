package linalg

import (
	"errors"
	"testing"

	"github.com/adhitiad/gotorch/src/dtype"
	"github.com/adhitiad/gotorch/src/errs"
	"github.com/adhitiad/gotorch/src/tensor"
)

func TestSolveVectorAndMatrixRHS(t *testing.T) {
	// A = [[3,1],[1,2]], b = [9,8] -> x = [2,3]
	a, err := tensor.From([]float64{3, 1, 1, 2}, 2, 2)
	if err != nil {
		t.Fatal(err)
	}
	defer a.Close()
	b, err := tensor.From([]float64{9, 8}, 2)
	if err != nil {
		t.Fatal(err)
	}
	defer b.Close()
	x, err := Solve(a, b)
	if err != nil {
		t.Fatal(err)
	}
	defer x.Close()
	xv, err := tensor.Read[float64](x)
	if err != nil {
		t.Fatal(err)
	}
	for i, want := range []float64{2, 3} {
		if diff := xv[i] - want; diff > 1e-12 || diff < -1e-12 {
			t.Fatalf("x[%d] = %g, want %g", i, xv[i], want)
		}
	}

	// B = [[9, 1],[8, 2]] -> X = [[2, 0],[3, 1]]
	B, err := tensor.From([]float64{9, 1, 8, 2}, 2, 2)
	if err != nil {
		t.Fatal(err)
	}
	defer B.Close()
	X, err := Solve(a, B)
	if err != nil {
		t.Fatal(err)
	}
	defer X.Close()
	XV, err := tensor.Read[float64](X)
	if err != nil {
		t.Fatal(err)
	}
	for i, want := range []float64{2, 0, 3, 1} {
		if diff := XV[i] - want; diff > 1e-12 || diff < -1e-12 {
			t.Fatalf("X[%d] = %g, want %g", i, XV[i], want)
		}
	}
}

func TestSolveFloat32(t *testing.T) {
	a, err := tensor.From([]float32{2, 0, 0, 4}, 2, 2)
	if err != nil {
		t.Fatal(err)
	}
	defer a.Close()
	b, err := tensor.From([]float32{2, 8}, 2)
	if err != nil {
		t.Fatal(err)
	}
	defer b.Close()
	x, err := Solve(a, b)
	if err != nil {
		t.Fatal(err)
	}
	defer x.Close()
	meta, _ := x.Metadata()
	if meta.DType() != dtype.Float32 {
		t.Fatalf("dtype = %s", meta.DType())
	}
	xv, _ := tensor.Read[float32](x)
	if xv[0] != 1 || xv[1] != 2 {
		t.Fatalf("got %v", xv)
	}
}

func TestSolveErrors(t *testing.T) {
	a, _ := tensor.From([]float64{1, 2, 3, 4, 5, 6}, 2, 3)
	defer a.Close()
	b, _ := tensor.From([]float64{1, 2}, 2)
	defer b.Close()
	if _, err := Solve(a, b); !errors.Is(err, errs.ErrInvalidShape) {
		t.Fatalf("non-square: got %v", err)
	}
	sq, _ := tensor.From([]float64{1, 0, 0, 1}, 2, 2)
	defer sq.Close()
	bad, _ := tensor.From([]float64{1, 2, 3}, 3)
	defer bad.Close()
	if _, err := Solve(sq, bad); !errors.Is(err, errs.ErrInvalidShape) {
		t.Fatalf("dimension mismatch: got %v", err)
	}
	sing, _ := tensor.From([]float64{1, 2, 2, 4}, 2, 2)
	defer sing.Close()
	if _, err := Solve(sing, b); !errors.Is(err, errs.ErrInvalidState) {
		t.Fatalf("singular: got %v", err)
	}
}
