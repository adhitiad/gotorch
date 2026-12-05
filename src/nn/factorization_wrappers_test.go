package nn

import (
	"testing"

	"github.com/adhitiad/gotorch/src/dtype"
)

func TestFactorizationWrappers(t *testing.T) {
	tape, ctx := newTestContext(t)
	defer tape.Close()

	t.Run("cholesky", func(t *testing.T) {
		a := variableOf(t, tape, newTestTensor(t, dtype.Float64, []int64{2, 2}, []float64{4, 2, 2, 3}), true)
		l, err := Cholesky(ctx, a)
		if err != nil {
			t.Fatal(err)
		}
		value := mustValue(t, l)
		defer value.Close()
		// A = [[4,2],[2,3]] = L*L^T dengan L = [[2,0],[1,sqrt(2)]].
		assertClose(t, "cholesky", tensorValues(t, value), []float64{2, 0, 1, 1.4142135623730951}, 1e-9)
	})

	t.Run("lu", func(t *testing.T) {
		a := variableOf(t, tape, newTestTensor(t, dtype.Float64, []int64{2, 2}, []float64{4, 3, 6, 3}), true)
		l, u, p, err := LU(ctx, a)
		if err != nil {
			t.Fatal(err)
		}
		if p.RequiresGrad() {
			t.Fatal("permutation leaf must not require grad")
		}
		lv := mustValue(t, l)
		defer lv.Close()
		uv := mustValue(t, u)
		defer uv.Close()
		pv := mustValue(t, p)
		defer pv.Close()
		_ = tensorValues(t, lv)
		_ = tensorValues(t, uv)
		_ = tensorValues(t, pv)
	})

	t.Run("qr", func(t *testing.T) {
		a := variableOf(t, tape, newTestTensor(t, dtype.Float64, []int64{2, 2}, []float64{1, 2, 3, 4}), true)
		q, r, err := QR(ctx, a)
		if err != nil {
			t.Fatal(err)
		}
		qv := mustValue(t, q)
		defer qv.Close()
		rv := mustValue(t, r)
		defer rv.Close()
		_ = tensorValues(t, qv)
		_ = tensorValues(t, rv)
	})

	t.Run("svd", func(t *testing.T) {
		a := variableOf(t, tape, newTestTensor(t, dtype.Float64, []int64{2, 2}, []float64{3, 0, 0, 4}), true)
		_, s, _, err := SVD(ctx, a)
		if err != nil {
			t.Fatal(err)
		}
		sv := mustValue(t, s)
		defer sv.Close()
		assertClose(t, "singular values", tensorValues(t, sv), []float64{4, 3}, 1e-9)
	})

	t.Run("eigen", func(t *testing.T) {
		a := variableOf(t, tape, newTestTensor(t, dtype.Float64, []int64{2, 2}, []float64{2, 1, 1, 2}), true)
		values, vectors, err := Eigen(ctx, a)
		if err != nil {
			t.Fatal(err)
		}
		vv := mustValue(t, values)
		defer vv.Close()
		mv := mustValue(t, vectors)
		defer mv.Close()
		assertClose(t, "eigenvalues", tensorValues(t, vv), []float64{1, 3}, 1e-9)
		if len(tensorValues(t, mv)) != 4 {
			t.Fatal("eigenvectors must be n x n")
		}
	})

	t.Run("least_squares", func(t *testing.T) {
		a := variableOf(t, tape, newTestTensor(t, dtype.Float64, []int64{3, 2}, []float64{0, 1, 1, 1, 2, 1}), true)
		b := variableOf(t, tape, newTestTensor(t, dtype.Float64, []int64{3}, []float64{1, 3, 5}), false)
		x, err := LeastSquares(ctx, a, b)
		if err != nil {
			t.Fatal(err)
		}
		xv := mustValue(t, x)
		defer xv.Close()
		assertClose(t, "least squares", tensorValues(t, xv), []float64{2, 1}, 1e-9)
	})
}
