package linalg

import (
	"math"
	"math/cmplx"
	"testing"

	"github.com/adhitiad/gotorch/src/dtype"
	"github.com/adhitiad/gotorch/src/tensor"
)

// readComplex membaca tensor kompleks (Complex64/Complex128) sebagai []complex128.
func readComplex(t *testing.T, x *tensor.Tensor) ([]complex128, []int64) {
	t.Helper()
	meta, err := x.Metadata()
	if err != nil {
		t.Fatal(err)
	}
	dims := meta.Shape().Dims()
	switch meta.DType() {
	case dtype.Complex64:
		values, err := tensor.Read[complex64](x)
		if err != nil {
			t.Fatal(err)
		}
		out := make([]complex128, len(values))
		for i, v := range values {
			out[i] = complex128(v)
		}
		return out, dims
	case dtype.Complex128:
		values, err := tensor.Read[complex128](x)
		if err != nil {
			t.Fatal(err)
		}
		return values, dims
	default:
		t.Fatalf("expected complex tensor, got %s", meta.DType())
		return nil, nil
	}
}

// complexRelativeError menghitung ||got-want|| / ||want||.
func complexRelativeError(got, want []complex128) float64 {
	if len(got) != len(want) {
		return math.Inf(1)
	}
	var diff2, ref2 float64
	for i := range want {
		d := got[i] - want[i]
		diff2 += real(d)*real(d) + imag(d)*imag(d)
		ref2 += real(want[i])*real(want[i]) + imag(want[i])*imag(want[i])
	}
	if ref2 == 0 {
		return math.Sqrt(diff2)
	}
	return math.Sqrt(diff2) / math.Sqrt(ref2)
}

// sortedComplex mengurutkan nilai kompleks berdasarkan (real, imag) untuk
// perbandingan spektrum sebagai multiset.
func sortedComplex(values []complex128) []complex128 {
	out := append([]complex128(nil), values...)
	for i := 1; i < len(out); i++ {
		for j := i; j > 0; j-- {
			a, b := out[j-1], out[j]
			if real(a) < real(b) || (real(a) == real(b) && imag(a) <= imag(b)) {
				break
			}
			out[j-1], out[j] = out[j], out[j-1]
		}
	}
	return out
}

// closeComplexSlices membandingkan dua spektrum sebagai multiset: setiap
// nilai got harus memiliki pasangan want terdekat yang belum terpakai dalam
// toleransi. Pencocokan per indeks setelah sorting rapuh terhadap noise
// floating-point ~1e-16 yang menggeser urutan pasangan konjugat antar
// arsitektur (mis. kontrak FMA di ARM64).
func closeComplexSlices(got, want []complex128, tolerance float64) bool {
	if len(got) != len(want) {
		return false
	}
	used := make([]bool, len(want))
	for _, g := range got {
		best := -1
		bestDist := tolerance
		for j, w := range want {
			if used[j] {
				continue
			}
			if d := cmplx.Abs(g - w); d <= bestDist {
				bestDist = d
				best = j
			}
		}
		if best < 0 {
			return false
		}
		used[best] = true
	}
	return true
}
