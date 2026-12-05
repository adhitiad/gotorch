package linalg

import (
	"errors"
	"math"
	"testing"

	"github.com/adhitiad/gotorch/src/errs"
	"github.com/adhitiad/gotorch/src/tensor"
)

func TestMatMulRank2Unchanged(t *testing.T) {
	a, err := tensor.From([]float64{1, 2, 3, 4, 5, 6}, 2, 3)
	if err != nil {
		t.Fatal(err)
	}
	defer a.Close()
	b, err := tensor.From([]float64{7, 8, 9, 10, 11, 12}, 3, 2)
	if err != nil {
		t.Fatal(err)
	}
	defer b.Close()
	out, err := MatMul(a, b)
	if err != nil {
		t.Fatal(err)
	}
	defer out.Close()
	values, dims := readAsFloat64(t, out)
	if dims[0] != 2 || dims[1] != 2 {
		t.Fatalf("dims = %v, want [2 2]", dims)
	}
	requireMaxDiff(t, "rank-2 matmul", values, []float64{58, 64, 139, 154}, 1e-12)
}

func TestMatMulBatchBroadcast(t *testing.T) {
	// a: [2,1,2,3] dan b: [1,3,3,2] -> out [2,3,2,2].
	aLabels := make([]float64, 0, 12)
	for i := 0; i < 12; i++ {
		aLabels = append(aLabels, float64(i+1))
	}
	bLabels := make([]float64, 0, 18)
	for i := 0; i < 18; i++ {
		bLabels = append(bLabels, float64(i+1)/2)
	}
	a, err := tensor.From(aLabels, 2, 1, 2, 3)
	if err != nil {
		t.Fatal(err)
	}
	defer a.Close()
	b, err := tensor.From(bLabels, 1, 3, 3, 2)
	if err != nil {
		t.Fatal(err)
	}
	defer b.Close()
	out, err := MatMul(a, b)
	if err != nil {
		t.Fatal(err)
	}
	defer out.Close()
	values, dims := readAsFloat64(t, out)
	if len(dims) != 4 || dims[0] != 2 || dims[1] != 3 || dims[2] != 2 || dims[3] != 2 {
		t.Fatalf("dims = %v, want [2 3 2 2]", dims)
	}
	for i := 0; i < 2; i++ {
		for j := 0; j < 3; j++ {
			as, err := tensor.From(aLabels[i*6:(i+1)*6], 2, 3)
			if err != nil {
				t.Fatal(err)
			}
			bs, err := tensor.From(bLabels[j*6:(j+1)*6], 3, 2)
			if err != nil {
				_ = as.Close()
				t.Fatal(err)
			}
			expected, err := MatMul(as, bs)
			_ = as.Close()
			_ = bs.Close()
			if err != nil {
				t.Fatal(err)
			}
			ev, _ := readAsFloat64(t, expected)
			_ = expected.Close()
			got := values[(i*3+j)*4 : (i*3+j+1)*4]
			requireMaxDiff(t, "batch slice", got, ev, 1e-12)
		}
	}
}

func TestMatMulBatchNoBroadcast(t *testing.T) {
	aLabels := []float64{1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12}
	bLabels := []float64{1, 0, 0, 1, 2, 1, 1, 0, 1, 1, 0, 2}
	a, err := tensor.From(aLabels, 2, 2, 3)
	if err != nil {
		t.Fatal(err)
	}
	defer a.Close()
	b, err := tensor.From(bLabels, 2, 3, 2)
	if err != nil {
		t.Fatal(err)
	}
	defer b.Close()
	out, err := MatMul(a, b)
	if err != nil {
		t.Fatal(err)
	}
	defer out.Close()
	values, dims := readAsFloat64(t, out)
	if len(dims) != 3 || dims[0] != 2 || dims[1] != 2 || dims[2] != 2 {
		t.Fatalf("dims = %v, want [2 2 2]", dims)
	}
	first := denseMatMul(aLabels[:6], 2, 3, bLabels[:6], 2)
	second := denseMatMul(aLabels[6:], 2, 3, bLabels[6:], 2)
	requireMaxDiff(t, "batch 0", values[:4], first, 1e-12)
	requireMaxDiff(t, "batch 1", values[4:], second, 1e-12)
}

func TestMatMulBatchErrors(t *testing.T) {
	a, err := tensor.From([]float64{1, 2, 3, 4, 5, 6, 7, 8}, 2, 2, 2)
	if err != nil {
		t.Fatal(err)
	}
	defer a.Close()
	b, err := tensor.From([]float64{1, 2, 3, 4, 5, 6}, 3, 2, 1)
	if err != nil {
		t.Fatal(err)
	}
	defer b.Close()
	if _, err := MatMul(a, b); !errors.Is(err, errs.ErrInvalidShape) {
		t.Fatalf("incompatible batch error = %v, want ErrInvalidShape", err)
	}
	inner, err := tensor.From([]float64{1, 2, 3, 4}, 2, 2)
	if err != nil {
		t.Fatal(err)
	}
	defer inner.Close()
	if _, err := MatMul(a, inner); err != nil {
		t.Fatalf("matching inner dims failed: %v", err)
	}
	nonFinite, err := tensor.From([]float64{math.NaN(), 0, 0, 1}, 2, 2)
	if err != nil {
		t.Fatal(err)
	}
	defer nonFinite.Close()
	if _, err := MatMul(nonFinite, inner); !errors.Is(err, errs.ErrInvalidArgument) {
		t.Fatalf("non-finite matmul error = %v, want ErrInvalidArgument", err)
	}
}
