package linalg

import (
	"errors"
	"math"
	"testing"

	"github.com/adhitiad/gotorch/src/dtype"
	"github.com/adhitiad/gotorch/src/errs"
	"github.com/adhitiad/gotorch/src/tensor"
)

func TestLUReconstruction(t *testing.T) {
	cases := []struct {
		name  string
		rows  int
		cols  int
		value []float64
	}{
		{"square", 3, 3, []float64{4, 3, 6, 3, 1, 2, 2, 5, 7}},
		{"tall", 3, 2, []float64{2, 1, 4, 3, 6, 5}},
		{"wide", 2, 3, []float64{1, 2, 3, 4, 5, 6}},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			a, err := tensor.From(tc.value, int64(tc.rows), int64(tc.cols))
			if err != nil {
				t.Fatal(err)
			}
			defer a.Close()
			l, u, p, err := LU(a)
			if err != nil {
				t.Fatal(err)
			}
			defer l.Close()
			defer u.Close()
			defer p.Close()
			lv, lDims := readAsFloat64(t, l)
			uv, uDims := readAsFloat64(t, u)
			pv, pDims := readAsFloat64(t, p)
			if lDims[0] != int64(tc.rows) || uDims[1] != int64(tc.cols) {
				t.Fatalf("unexpected factor shapes L%v U%v", lDims, uDims)
			}
			pa := denseMatMul(pv, tc.rows, int(pDims[1]), tc.value, tc.cols)
			lu := denseMatMul(lv, tc.rows, int(lDims[1]), uv, tc.cols)
			requireRelative(t, "P*A = L*U", lu, pa, 1e-12)
			k := tc.rows
			if tc.cols < k {
				k = tc.cols
			}
			for i := 0; i < tc.rows; i++ {
				for j := 0; j < k; j++ {
					switch {
					case j > i && lv[i*k+j] != 0:
						t.Fatalf("L[%d,%d] = %g, want 0 above diagonal", i, j, lv[i*k+j])
					case j == i && lv[i*k+j] != 1:
						t.Fatalf("L[%d,%d] = %g, want unit diagonal", i, j, lv[i*k+j])
					}
				}
			}
			for i := 0; i < k; i++ {
				for j := 0; j < i; j++ {
					if uv[i*tc.cols+j] != 0 {
						t.Fatalf("U[%d,%d] = %g, want 0 (upper)", i, j, uv[i*tc.cols+j])
					}
				}
			}
		})
	}
}

func TestLUHilbertResidual(t *testing.T) {
	const n = 4
	a, err := tensor.From(hilbertDense(n), n, n)
	if err != nil {
		t.Fatal(err)
	}
	defer a.Close()
	l, u, p, err := LU(a)
	if err != nil {
		t.Fatal(err)
	}
	defer l.Close()
	defer u.Close()
	defer p.Close()
	lv, _ := readAsFloat64(t, l)
	uv, _ := readAsFloat64(t, u)
	pv, _ := readAsFloat64(t, p)
	pa := denseMatMul(pv, n, n, hilbertDense(n), n)
	lu := denseMatMul(lv, n, n, uv, n)
	requireRelative(t, "hilbert PA=LU", lu, pa, 1e-10)
}

func TestLUErrors(t *testing.T) {
	singular, err := tensor.From([]float64{1, 2, 2, 4}, 2, 2)
	if err != nil {
		t.Fatal(err)
	}
	defer singular.Close()
	if _, _, _, err := LU(singular); !errors.Is(err, errs.ErrInvalidState) {
		t.Fatalf("singular LU error = %v, want ErrInvalidState", err)
	}
	nonFinite, err := tensor.From([]float64{math.NaN(), 0, 0, 1}, 2, 2)
	if err != nil {
		t.Fatal(err)
	}
	defer nonFinite.Close()
	if _, _, _, err := LU(nonFinite); !errors.Is(err, errs.ErrInvalidArgument) {
		t.Fatalf("non-finite LU error = %v, want ErrInvalidArgument", err)
	}
	zeroPivot, err := tensor.From([]float64{1, 0, 0, 0}, 2, 2)
	if err != nil {
		t.Fatal(err)
	}
	defer zeroPivot.Close()
	if _, _, _, err := LU(zeroPivot); !errors.Is(err, errs.ErrInvalidState) {
		t.Fatalf("zero-pivot LU error = %v, want ErrInvalidState", err)
	}
}

func TestLUFloat32(t *testing.T) {
	a, err := tensor.From([]float32{4, 3, 6, 3}, 2, 2)
	if err != nil {
		t.Fatal(err)
	}
	defer a.Close()
	l, u, p, err := LU(a)
	if err != nil {
		t.Fatal(err)
	}
	defer l.Close()
	defer u.Close()
	defer p.Close()
	meta, err := l.Metadata()
	if err != nil {
		t.Fatal(err)
	}
	if meta.DType() != dtype.Float32 {
		t.Fatalf("L dtype = %s, want float32", meta.DType())
	}
	lv, _ := readAsFloat64(t, l)
	uv, _ := readAsFloat64(t, u)
	pv, _ := readAsFloat64(t, p)
	pa := denseMatMul(pv, 2, 2, []float64{4, 3, 6, 3}, 2)
	lu := denseMatMul(lv, 2, 2, uv, 2)
	requireRelative(t, "float32 PA=LU", lu, pa, 1e-6)
}
