package linalg

import (
	"errors"
	"math"
	"testing"

	"github.com/adhitiad/gotorch/src/errs"
	"github.com/adhitiad/gotorch/src/tensor"
)

func TestTranspose(t *testing.T) {
	matrix, err := tensor.From([]float64{1, 2, 3, 4, 5, 6}, 2, 3)
	if err != nil {
		t.Fatal(err)
	}
	defer matrix.Close()
	transposed, err := Transpose(matrix)
	if err != nil {
		t.Fatal(err)
	}
	defer transposed.Close()
	values, dims := readAsFloat64(t, transposed)
	if dims[0] != 3 || dims[1] != 2 {
		t.Fatalf("dims = %v, want [3 2]", dims)
	}
	requireMaxDiff(t, "rank-2 transpose", values, []float64{1, 4, 2, 5, 3, 6}, 1e-12)

	cube, err := tensor.From([]float64{1, 2, 3, 4, 5, 6, 7, 8}, 2, 2, 2)
	if err != nil {
		t.Fatal(err)
	}
	defer cube.Close()
	permuted, err := Transpose(cube, 2, 0, 1)
	if err != nil {
		t.Fatal(err)
	}
	defer permuted.Close()
	pv, pDims := readAsFloat64(t, permuted)
	if pDims[0] != 2 || pDims[1] != 2 || pDims[2] != 2 {
		t.Fatalf("dims = %v, want [2 2 2]", pDims)
	}
	// out[i,j,k] = in[j,k,i] untuk permutasi (2,0,1).
	for i := 0; i < 2; i++ {
		for j := 0; j < 2; j++ {
			for k := 0; k < 2; k++ {
				want := float64(1 + j*4 + k*2 + i)
				if got := pv[i*4+j*2+k]; got != want {
					t.Fatalf("out[%d,%d,%d] = %g, want %g", i, j, k, got, want)
				}
			}
		}
	}
	identity, err := Transpose(cube, 0, 1, 2)
	if err != nil {
		t.Fatal(err)
	}
	defer identity.Close()
	iv, _ := readAsFloat64(t, identity)
	requireMaxDiff(t, "identity permutation", iv, []float64{1, 2, 3, 4, 5, 6, 7, 8}, 1e-12)
}

func TestTransposeErrors(t *testing.T) {
	x, err := tensor.From([]float64{1, 2, 3, 4}, 2, 2)
	if err != nil {
		t.Fatal(err)
	}
	defer x.Close()
	if _, err := Transpose(x, 0, 0); !errors.Is(err, errs.ErrInvalidShape) {
		t.Fatalf("duplicate axis = %v, want ErrInvalidShape", err)
	}
	if _, err := Transpose(x, 0); !errors.Is(err, errs.ErrInvalidShape) {
		t.Fatalf("incomplete permutation = %v, want ErrInvalidShape", err)
	}
	if _, err := Transpose(x, 0, 2); !errors.Is(err, errs.ErrInvalidShape) {
		t.Fatalf("out-of-range axis = %v, want ErrInvalidShape", err)
	}
	nonFinite, err := tensor.From([]float64{1, math.NaN(), 3, 4}, 2, 2)
	if err != nil {
		t.Fatal(err)
	}
	defer nonFinite.Close()
	if _, err := Transpose(nonFinite); !errors.Is(err, errs.ErrInvalidArgument) {
		t.Fatalf("non-finite = %v, want ErrInvalidArgument", err)
	}
}
