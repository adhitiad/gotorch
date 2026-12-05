package linalg

import (
	"testing"

	"github.com/adhitiad/gotorch/src/tensor"
)

// TestSolveHilbertBackwardError memisahkan backward error (kecil, tanda
// algoritma stabil) dari forward error (membesar sesuai condition number)
// pada fixture ill-conditioned Hilbert 6x6 dengan solusi eksak ones.
func TestSolveHilbertBackwardError(t *testing.T) {
	const n = 6
	h := hilbertDense(n)
	b := make([]float64, n)
	for i := 0; i < n; i++ {
		for j := 0; j < n; j++ {
			b[i] += h[i*n+j]
		}
	}
	a, err := tensor.From(h, n, n)
	if err != nil {
		t.Fatal(err)
	}
	defer a.Close()
	rhs, err := tensor.From(b, n)
	if err != nil {
		t.Fatal(err)
	}
	defer rhs.Close()
	x, err := Solve(a, rhs)
	if err != nil {
		t.Fatal(err)
	}
	defer x.Close()
	xv, _ := readAsFloat64(t, x)
	ax := denseMatMul(h, n, n, xv, 1)
	residual := make([]float64, n)
	for i := range residual {
		residual[i] = ax[i] - b[i]
	}
	denominator := frobenius(h)*frobenius(xv) + frobenius(b)
	backward := frobenius(residual) / denominator
	if backward > 1e-14 {
		t.Fatalf("backward error = %g, want <= 1e-14", backward)
	}
	ones := make([]float64, n)
	for i := range ones {
		ones[i] = 1
	}
	forward := relativeError(xv, ones)
	if forward > 1e-5 {
		t.Fatalf("forward error = %g, want bounded by conditioning (<= 1e-5)", forward)
	}

	hu, hs, hvt, err := SVD(a)
	if err != nil {
		t.Fatal(err)
	}
	defer hu.Close()
	defer hs.Close()
	defer hvt.Close()
	sv, _ := readAsFloat64(t, hs)
	cond := sv[0] / sv[n-1]
	if cond < 1e6 {
		t.Fatalf("hilbert6 condition number = %g, want > 1e6", cond)
	}
}
