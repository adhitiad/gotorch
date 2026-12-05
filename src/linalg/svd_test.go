package linalg

import (
	"errors"
	"math"
	"testing"

	"github.com/adhitiad/gotorch/src/errs"
	"github.com/adhitiad/gotorch/src/tensor"
)

func checkSVDResult(t *testing.T, u, s, vt *tensor.Tensor, rows, cols int, original []float64) {
	t.Helper()
	uv, uDims := readAsFloat64(t, u)
	sv, sDims := readAsFloat64(t, s)
	vtv, vtDims := readAsFloat64(t, vt)
	k := rows
	if cols < k {
		k = cols
	}
	if uDims[0] != int64(rows) || uDims[1] != int64(k) || sDims[0] != int64(k) || vtDims[0] != int64(k) || vtDims[1] != int64(cols) {
		t.Fatalf("unexpected SVD shapes U%v S%v VT%v", uDims, sDims, vtDims)
	}
	utu := denseMatMul(transposeDense(uv, rows, k), k, rows, uv, k)
	requireMaxDiff(t, "U^T U = I", utu, identityDense(k), 1e-10)
	vtvT := denseMatMul(vtv, k, cols, transposeDense(vtv, k, cols), k)
	requireMaxDiff(t, "V^T V = I", vtvT, identityDense(k), 1e-10)
	for i := 1; i < len(sv); i++ {
		if sv[i] > sv[i-1] {
			t.Fatalf("singular values not sorted descending: %v", sv)
		}
	}
	scaled := denseDiagScale(uv, rows, k, sv)
	reconstructed := denseMatMul(scaled, rows, k, vtv, cols)
	requireRelative(t, "A = U*S*V^T", reconstructed, original, 1e-10)
}

func TestSVDReconstruction(t *testing.T) {
	cases := []struct {
		name string
		rows int
		cols int
		data []float64
	}{
		{"tall", 4, 3, []float64{1, 2, 3, 4, 5, 6, 7, 8, 10, 1, 0, 2}},
		{"wide", 3, 4, []float64{1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 13}},
		{"square", 3, 3, []float64{2, -1, 0, -1, 2, -1, 0, -1, 2}},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			a, err := tensor.From(tc.data, int64(tc.rows), int64(tc.cols))
			if err != nil {
				t.Fatal(err)
			}
			defer a.Close()
			u, s, vt, err := SVD(a)
			if err != nil {
				t.Fatal(err)
			}
			defer u.Close()
			defer s.Close()
			defer vt.Close()
			checkSVDResult(t, u, s, vt, tc.rows, tc.cols, tc.data)
		})
	}
}

func TestSVDKnownSingularValues(t *testing.T) {
	a, err := tensor.From([]float64{3, 0, 0, -4}, 2, 2)
	if err != nil {
		t.Fatal(err)
	}
	defer a.Close()
	u, s, vt, err := SVD(a)
	if err != nil {
		t.Fatal(err)
	}
	defer u.Close()
	defer s.Close()
	defer vt.Close()
	sv, _ := readAsFloat64(t, s)
	requireMaxDiff(t, "singular values", sv, []float64{4, 3}, 1e-12)

	rotation, err := tensor.From([]float64{1, 1, 1, -1}, 2, 2)
	if err != nil {
		t.Fatal(err)
	}
	defer rotation.Close()
	u2, s2, vt2, err := SVD(rotation)
	if err != nil {
		t.Fatal(err)
	}
	defer u2.Close()
	defer s2.Close()
	defer vt2.Close()
	sv2, _ := readAsFloat64(t, s2)
	requireMaxDiff(t, "rotation singular values", sv2, []float64{math.Sqrt2, math.Sqrt2}, 1e-12)
	checkSVDResult(t, u2, s2, vt2, 2, 2, []float64{1, 1, 1, -1})
}

func TestSVDRankDeficientAndZero(t *testing.T) {
	rankOne, err := tensor.From([]float64{1, 2, 2, 4}, 2, 2)
	if err != nil {
		t.Fatal(err)
	}
	defer rankOne.Close()
	u, s, vt, err := SVD(rankOne)
	if err != nil {
		t.Fatal(err)
	}
	defer u.Close()
	defer s.Close()
	defer vt.Close()
	sv, _ := readAsFloat64(t, s)
	requireMaxDiff(t, "rank-one singular values", sv, []float64{5, 0}, 1e-12)
	checkSVDResult(t, u, s, vt, 2, 2, []float64{1, 2, 2, 4})

	zero, err := tensor.From([]float64{0, 0, 0, 0, 0, 0}, 2, 3)
	if err != nil {
		t.Fatal(err)
	}
	defer zero.Close()
	uz, sz, vtz, err := SVD(zero)
	if err != nil {
		t.Fatal(err)
	}
	defer uz.Close()
	defer sz.Close()
	defer vtz.Close()
	checkSVDResult(t, uz, sz, vtz, 2, 3, []float64{0, 0, 0, 0, 0, 0})
}

func TestSVDConditionEstimate(t *testing.T) {
	diagonal, err := tensor.From([]float64{1, 0, 0, 1e-6}, 2, 2)
	if err != nil {
		t.Fatal(err)
	}
	defer diagonal.Close()
	u, s, vt, err := SVD(diagonal)
	if err != nil {
		t.Fatal(err)
	}
	defer u.Close()
	defer s.Close()
	defer vt.Close()
	sv, _ := readAsFloat64(t, s)
	if got := sv[0] / sv[1]; math.Abs(got-1e6) > 1e-3 {
		t.Fatalf("condition estimate = %g, want 1e6", got)
	}

	hilbert, err := tensor.From(hilbertDense(4), 4, 4)
	if err != nil {
		t.Fatal(err)
	}
	defer hilbert.Close()
	hu, hs, hvt, err := SVD(hilbert)
	if err != nil {
		t.Fatal(err)
	}
	defer hu.Close()
	defer hs.Close()
	defer hvt.Close()
	hsv, _ := readAsFloat64(t, hs)
	if cond := hsv[0] / hsv[3]; cond < 1e4 {
		t.Fatalf("hilbert4 condition estimate = %g, want > 1e4 (ill-conditioned)", cond)
	}
}

func TestSVDErrors(t *testing.T) {
	nonFinite, err := tensor.From([]float64{1, math.Inf(1), 0, 1}, 2, 2)
	if err != nil {
		t.Fatal(err)
	}
	defer nonFinite.Close()
	if _, _, _, err := SVD(nonFinite); !errors.Is(err, errs.ErrInvalidArgument) {
		t.Fatalf("non-finite SVD error = %v, want ErrInvalidArgument", err)
	}
}
