package nn

import (
	"math"
	"testing"

	"github.com/adhitiad/gotorch/src/dtype"
)

// t284NaiveMatMul menghitung referensi i,j,k independen di dalam test.
func t284NaiveMatMul(left, right tensorData) []float64 {
	rows := int(left.dims[0])
	inner := int(left.dims[1])
	cols := int(right.dims[1])
	out := make([]float64, rows*cols)
	for i := 0; i < rows; i++ {
		for j := 0; j < cols; j++ {
			total := 0.0
			for k := 0; k < inner; k++ {
				total += left.values[i*inner+k] * right.values[k*cols+j]
			}
			out[i*cols+j] = total
		}
	}
	return out
}

func t284AssertBits(t *testing.T, label string, got, want []float64) {
	t.Helper()
	if len(got) != len(want) {
		t.Fatalf("%s: len got=%d want=%d", label, len(got), len(want))
	}
	for i := range want {
		if math.IsNaN(want[i]) {
			if !math.IsNaN(got[i]) {
				t.Fatalf("%s[%d]: got %v want NaN", label, i, got[i])
			}
			continue
		}
		if math.Float64bits(got[i]) != math.Float64bits(want[i]) {
			t.Fatalf("%s[%d]: bits got %v want %v", label, i, got[i], want[i])
		}
	}
}

// T28.4: reorder loop i,k,j pada matMulData bit-identical terhadap loop
// naif i,j,k lama untuk berbagai bentuk, nilai khusus, dan dimensi kosong.
func TestT284MatMulDataBitIdenticalToNaive(t *testing.T) {
	cases := []struct {
		name         string
		aDims, bDims []int64
		aVals, bVals []float64
	}{
		{
			name:  "rectangular",
			aDims: []int64{2, 3}, bDims: []int64{3, 2},
			aVals: []float64{1, 2, 3, 4, 5, 6},
			bVals: []float64{1, 0, 0, 1, 1, 1},
		},
		{
			name:  "vector_shapes",
			aDims: []int64{4, 1}, bDims: []int64{1, 5},
			aVals: []float64{1, -2, 3, -4},
			bVals: []float64{0.5, 1.5, -0.5, 2, -1},
		},
		{
			name:  "zeros_and_negatives",
			aDims: []int64{3, 3}, bDims: []int64{3, 3},
			aVals: []float64{0, -1, 2, -3, 0, 0.25, 5, -0.5, 1.5},
			bVals: []float64{2, 0, -1, 0.5, -2, 3, 1, 1, -0.75},
		},
		{
			name:  "special_values",
			aDims: []int64{2, 2}, bDims: []int64{2, 2},
			aVals: []float64{math.Inf(1), 0, 1, 2},
			bVals: []float64{1, 2, 3, math.Inf(1)},
		},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			left := tensorData{values: tc.aVals, dtype: dtype.Float64, dims: tc.aDims}
			right := tensorData{values: tc.bVals, dtype: dtype.Float64, dims: tc.bDims}
			got, err := matMulData(left, right)
			if err != nil {
				t.Fatal(err)
			}
			wantDims := []int64{tc.aDims[0], tc.bDims[1]}
			if len(got.dims) != 2 || got.dims[0] != wantDims[0] || got.dims[1] != wantDims[1] {
				t.Fatalf("dims=%v want %v", got.dims, wantDims)
			}
			t284AssertBits(t, "matMulData vs naive", got.values, t284NaiveMatMul(left, right))
		})
	}

	t.Run("empty_rows", func(t *testing.T) {
		left := tensorData{values: []float64{}, dtype: dtype.Float64, dims: []int64{0, 3}}
		right := tensorData{values: []float64{1, 2, 3, 4, 5, 6}, dtype: dtype.Float64, dims: []int64{3, 2}}
		got, err := matMulData(left, right)
		if err != nil {
			t.Fatal(err)
		}
		if len(got.values) != 0 || len(got.dims) != 2 || got.dims[0] != 0 || got.dims[1] != 2 {
			t.Fatalf("empty rows result dims=%v len=%d", got.dims, len(got.values))
		}
	})
	t.Run("empty_inner", func(t *testing.T) {
		left := tensorData{values: []float64{}, dtype: dtype.Float64, dims: []int64{2, 0}}
		right := tensorData{values: []float64{}, dtype: dtype.Float64, dims: []int64{0, 3}}
		got, err := matMulData(left, right)
		if err != nil {
			t.Fatal(err)
		}
		t284AssertBits(t, "empty inner", got.values, []float64{0, 0, 0, 0, 0, 0})
	})
}
