package linalg

import (
	"errors"
	"math"
	"testing"

	"github.com/adhitiad/gotorch/src/errs"
	"github.com/adhitiad/gotorch/src/tensor"
)

func TestQRTallAndWide(t *testing.T) {
	cases := []struct {
		name string
		rows int
		cols int
		data []float64
	}{
		{"tall", 4, 3, []float64{1, 2, 3, 4, 5, 6, 7, 8, 10, 1, 0, 2}},
		{"wide", 2, 3, []float64{1, 2, 3, 4, 5, 6}},
		{"square", 3, 3, []float64{2, -1, 0, -1, 2, -1, 0, -1, 2}},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			a, err := tensor.From(tc.data, int64(tc.rows), int64(tc.cols))
			if err != nil {
				t.Fatal(err)
			}
			defer a.Close()
			q, r, err := QR(a)
			if err != nil {
				t.Fatal(err)
			}
			defer q.Close()
			defer r.Close()
			qv, qDims := readAsFloat64(t, q)
			rv, rDims := readAsFloat64(t, r)
			k := tc.rows
			if tc.cols < k {
				k = tc.cols
			}
			if qDims[0] != int64(tc.rows) || qDims[1] != int64(k) || rDims[0] != int64(k) || rDims[1] != int64(tc.cols) {
				t.Fatalf("unexpected shapes Q%v R%v", qDims, rDims)
			}
			qtq := denseMatMul(transposeDense(qv, tc.rows, k), k, tc.rows, qv, k)
			requireMaxDiff(t, "Q^T Q = I", qtq, identityDense(k), 1e-12)
			reconstructed := denseMatMul(qv, tc.rows, k, rv, tc.cols)
			requireRelative(t, "A = Q*R", reconstructed, tc.data, 1e-12)
			// Elemen di bawah diagonal R dihitung oleh refleksi Householder,
			// bukan nol struktural, jadi residu floating-point ~1e-16 dapat
			// muncul tergantung kontrak FMA arsitektur (mis. ARM64); pakai
			// toleransi yang sama dengan pemeriksaan rekonstruksi di atas.
			for i := 0; i < k; i++ {
				for j := 0; j < i && j < tc.cols; j++ {
					if math.Abs(rv[i*tc.cols+j]) > 1e-12 {
						t.Fatalf("R[%d,%d] = %g, want 0 (upper)", i, j, rv[i*tc.cols+j])
					}
				}
			}
		})
	}
}

func TestQRZeroColumn(t *testing.T) {
	a, err := tensor.From([]float64{0, 1, 0, 2, 0, 3}, 3, 2)
	if err != nil {
		t.Fatal(err)
	}
	defer a.Close()
	q, r, err := QR(a)
	if err != nil {
		t.Fatal(err)
	}
	defer q.Close()
	defer r.Close()
	qv, _ := readAsFloat64(t, q)
	rv, _ := readAsFloat64(t, r)
	reconstructed := denseMatMul(qv, 3, 2, rv, 2)
	requireRelative(t, "zero column A = Q*R", reconstructed, []float64{0, 1, 0, 2, 0, 3}, 1e-12)
}

func TestQRErrors(t *testing.T) {
	nonFinite, err := tensor.From([]float64{1, math.NaN(), 0, 1}, 2, 2)
	if err != nil {
		t.Fatal(err)
	}
	defer nonFinite.Close()
	if _, _, err := QR(nonFinite); !errors.Is(err, errs.ErrInvalidArgument) {
		t.Fatalf("non-finite QR error = %v, want ErrInvalidArgument", err)
	}
	rankOne, err := tensor.From([]float64{1, 2, 2, 4}, 2, 2)
	if err != nil {
		t.Fatal(err)
	}
	defer rankOne.Close()
	q, r, err := QR(rankOne)
	if err != nil {
		t.Fatalf("rank-deficient QR should still factor: %v", err)
	}
	defer q.Close()
	defer r.Close()
	qv, _ := readAsFloat64(t, q)
	rv, _ := readAsFloat64(t, r)
	requireRelative(t, "rank-one A = Q*R", denseMatMul(qv, 2, 2, rv, 2), []float64{1, 2, 2, 4}, 1e-12)
}
