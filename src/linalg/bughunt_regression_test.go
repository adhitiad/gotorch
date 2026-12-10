package linalg

import (
	"math"
	"testing"

	"github.com/adhitiad/gotorch/src/tensor"
)

func bughuntNormValue(t *testing.T, values []float64) float64 {
	t.Helper()
	x, err := tensor.From(values, int64(len(values)))
	if err != nil {
		t.Fatal(err)
	}
	defer x.Close()
	out, err := Norm(x, NormL2)
	if err != nil {
		t.Fatal(err)
	}
	defer out.Close()
	vals, err := tensor.Read[float64](out)
	if err != nil {
		t.Fatal(err)
	}
	if len(vals) != 1 {
		t.Fatalf("norm result len=%d, want 1", len(vals))
	}
	return vals[0]
}

// Norma L2 dari nilai finite besar/kecil tidak boleh overflow ke Inf
// atau underflow ke 0 akibat kuadrat antara.
func TestBughuntNormL2ExtremeScale(t *testing.T) {
	if got := bughuntNormValue(t, []float64{1e200, 1e200}); math.IsInf(got, 0) || math.Abs(got/(1.4142135623730951e200)-1) > 1e-12 {
		t.Fatalf("norm([1e200,1e200])=%v, want ~1.414e200 finite", got)
	}
	if got := bughuntNormValue(t, []float64{1e-200, 1e-200}); got == 0 || math.Abs(got/(1.4142135623730951e-200)-1) > 1e-12 {
		t.Fatalf("norm([1e-200,1e-200])=%v, want ~1.414e-200", got)
	}
}
