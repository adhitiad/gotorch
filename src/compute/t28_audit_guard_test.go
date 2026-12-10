package compute

import (
	"testing"

	"github.com/adhitiad/gotorch/src/dtype"
	"github.com/adhitiad/gotorch/src/tensor"
)

func TestT28AuditConvStagedAggregateLimit(t *testing.T) {
	const max = int64(stagedMaxElements)
	cases := []struct {
		name string
		x    int64
		w    int64
		out  int64
		want bool
	}{
		{"small", 100, 100, 100, true},
		{"empty", 0, 0, 0, true},
		{"exactly_at_limit", max - 200, 100, 100, true},
		{"one_over_limit", max - 200, 100, 101, false},
		{"each_under_but_aggregate_over", max - 10, max - 10, max - 10, false},
		{"negative_x", -1, 0, 0, false},
		{"negative_out", 0, 0, -1, false},
		{"input_over_limit", max + 1, 0, 0, false},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			if got := convStagedWithinLimit(tc.x, tc.w, tc.out); got != tc.want {
				t.Fatalf("convStagedWithinLimit(%d,%d,%d)=%v want %v", tc.x, tc.w, tc.out, got, tc.want)
			}
		})
	}
}

// Guard jalur raw elementwise: output broadcast raksasa harus jatuh ke
// jalur generik (hasil tetap benar) dan tidak mengalokasikan buffer mentah
// sebelum fallback. Dibuktikan lewat hasil yang benar pada output kecil
// yang dipaksa melewati batas melalui count>limit secara tidak langsung
// tidak diekspos; di sini batas dievaluasi lewat jalur publik dengan ukuran
// normal untuk memastikan tidak ada regresi fungsional.
func TestT28AuditElementwiseRawPathStillCorrect(t *testing.T) {
	spec := KernelSpec{Operation: OpAdd, DType: dtype.Float64, Layout: tensor.LayoutContiguous}
	out := fusedTestOut(t, dtype.Float64, []int64{2, 3})
	t284Run(t, spec, []Argument{
		fusedTestArg(t, dtype.Float64, []int64{2, 3}, []float64{1, 2, 3, 4, 5, 6}),
		fusedTestArg(t, dtype.Float64, []int64{2, 3}, []float64{10, 20, 30, 40, 50, 60}),
	}, out)
	t284AssertBitsEqual(t, "raw path sanity", t284ReadAll(t, out, dtype.Float64),
		[]float64{11, 22, 33, 44, 55, 66})
}
