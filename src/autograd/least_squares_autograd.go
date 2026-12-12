package autograd

import (
	"context"
	"fmt"

	"github.com/adhitiad/gotorch/src/errs"
	"github.com/adhitiad/gotorch/src/linalg"
	"github.com/adhitiad/gotorch/src/tensor"
)

// LeastSquares records the minimum-norm least-squares solution of A X = B.
// Gradient membutuhkan A ber-kolom penuh (full column rank); rank-deficient A
// menghasilkan errs.ErrInvalidState saat backward/JVP.
func (t *Tape) LeastSquares(a, b *Variable) (*Variable, error) {
	if t == nil {
		return nil, errs.ErrInvalidArgument
	}
	aValue, err := a.Value()
	if err != nil {
		return nil, err
	}
	defer aValue.Close()
	bValue, err := b.Value()
	if err != nil {
		return nil, err
	}
	defer bValue.Close()
	out, err := linalg.LeastSquares(aValue, bValue)
	if err != nil {
		return nil, err
	}
	defer out.Close()
	op := Operation{
		Name:     "least_squares",
		Backward: leastSquaresBackward,
		Forward:  leastSquaresForward,
		Recompute: func(_ context.Context, inputs []*tensor.Tensor) (*tensor.Tensor, error) {
			if len(inputs) != 2 {
				return nil, errs.ErrInvalidArgument
			}
			return linalg.LeastSquares(inputs[0], inputs[1])
		},
	}
	return t.applyOperation(op, []*Variable{a, b}, out)
}

// leastSquaresSVDFactors memvalidasi rank kolom penuh A (m x n) dari
// singular value-nya dan mengembalikan faktor SVD tereduksi. Toleransi
// relatif terhadap s[0] (bukan s[0]^2 seperti persamaan normal), mirip
// batas di linalg.LeastSquares: masalah berkondisi baik sampai ~1e8
// tetap dapat di-backward dengan akurat via SVD, sedangkan persamaan
// normal menghancurkan presisi kuadratik (cond(A^T A) = cond(A)^2) dan
// menolaknya sebagai singular.
func leastSquaresSVDFactors(input *tensor.Tensor, m, n int) (u, s, vt []float64, err error) {
	u, s, vt, _, _, _, err = svdDecomposition(input)
	if err != nil {
		return nil, nil, nil, err
	}
	if len(s) < n {
		return nil, nil, nil, fmt.Errorf("%w: matrix is rank-deficient (underdetermined for full-column-rank gradient)", errs.ErrInvalidState)
	}
	const eps = 2.220446049250313e-16
	limit := float64(m)
	if n > m {
		limit = float64(n)
	}
	tol := limit * eps * s[0]
	for _, sv := range s {
		if !(sv > tol) {
			return nil, nil, nil, fmt.Errorf("%w: singular value %g at or below rank tolerance %g", errs.ErrInvalidState, sv, tol)
		}
	}
	return u, s, vt, nil
}

// leastSquaresNormalInvApply menghitung (A^T A)^{-1} X = V Σ^{-2} V^T X
// dari faktor SVD A = U Σ V^T (A harus full column rank).
func leastSquaresNormalInvApply(vt []float64, s []float64, n int, x []float64, cols int) []float64 {
	t1 := denseMatMul(vt, n, n, x, cols)
	for i := 0; i < n; i++ {
		inv := 1 / (s[i] * s[i])
		for c := 0; c < cols; c++ {
			t1[i*cols+c] *= inv
		}
	}
	return denseMatMul(denseTranspose(vt, n, n), n, n, t1, cols)
}

// leastSquaresResidual menghitung r = b - A*x untuk b m x cols.
func leastSquaresResidual(a []float64, b []float64, x []float64, m, n, cols int) []float64 {
	ax := denseMatMul(a, m, n, x, cols)
	r := make([]float64, m*cols)
	for i := range r {
		r[i] = b[i] - ax[i]
	}
	return r
}

func leastSquaresBackward(_ context.Context, gradOutput *tensor.Tensor, inputs []*tensor.Tensor, output *tensor.Tensor) ([]*tensor.Tensor, error) {
	if len(inputs) != 2 || output == nil {
		return nil, errs.ErrInvalidArgument
	}
	av, dt, adims, err := readNumbers(inputs[0])
	if err != nil {
		return nil, err
	}
	if len(adims) != 2 {
		return nil, errs.ErrInvalidShape
	}
	m, n := int(adims[0]), int(adims[1])
	xv, _, xdims, err := readNumbers(output)
	if err != nil {
		return nil, err
	}
	gx, _, gdims, err := readNumbers(gradOutput)
	if err != nil {
		return nil, err
	}
	if !sameDims(gdims, xdims) {
		return nil, errs.ErrGradientShapeMismatch
	}
	cols := 1
	if len(xdims) == 2 {
		cols = int(xdims[1])
	}
	_, sValues, vtValues, err := leastSquaresSVDFactors(inputs[0], m, n)
	if err != nil {
		return nil, fmt.Errorf("least squares gradient requires full column rank: %w", err)
	}
	z := leastSquaresNormalInvApply(vtValues, sValues, n, gx, cols)
	db := denseMatMul(av, m, n, z, cols)
	bv, _, bdims, err := readNumbers(inputs[1])
	if err != nil {
		return nil, err
	}
	if int(bdims[0]) != m {
		return nil, errs.ErrGradientShapeMismatch
	}
	residual := leastSquaresResidual(av, bv, xv, m, n, cols)
	da := make([]float64, m*n)
	for i := 0; i < m; i++ {
		for j := 0; j < n; j++ {
			var sum float64
			for c := 0; c < cols; c++ {
				sum += db[i*cols+c] * xv[j*cols+c]
				// dA^+ b = N^{-1} dA^T r - ...: kontribusi residual ke dA.
				sum -= residual[i*cols+c] * z[j*cols+c]
			}
			da[i*n+j] = -sum
		}
	}
	// Bentuk gradB mengikuti bentuk asli B (bdims), termasuk B rank-2
	// satu kolom [m,1] yang sebelumnya keliru dipaksa menjadi [m].
	bDims := append([]int64(nil), bdims...)
	gradB, err := numberTensor(dt, db, bDims...)
	if err != nil {
		return nil, err
	}
	gradA, err := numberTensor(dt, da, int64(m), int64(n))
	if err != nil {
		_ = gradB.Close()
		return nil, err
	}
	return []*tensor.Tensor{gradA, gradB}, nil
}

func leastSquaresForward(_ context.Context, inputs []*tensor.Tensor, tangents []*tensor.Tensor, output *tensor.Tensor) (*tensor.Tensor, error) {
	if len(inputs) != 2 || len(tangents) != 2 || output == nil {
		return nil, errs.ErrNoGradient
	}
	av, dt, adims, err := readNumbers(inputs[0])
	if err != nil {
		return nil, err
	}
	m, n := int(adims[0]), int(adims[1])
	xv, _, xdims, err := readNumbers(output)
	if err != nil {
		return nil, err
	}
	cols := 1
	if len(xdims) == 2 {
		cols = int(xdims[1])
	}
	var rhs []float64
	if tangents[1] != nil {
		db, _, dbdims, err := readNumbers(tangents[1])
		if err != nil {
			return nil, err
		}
		// Bentuk tangent harus sama dengan B primal apa adanya —
		// termasuk rank-2 satu kolom [m,1] (perbaikan yang sama
		// seperti backward di baris bawah); mematok [m] saat cols==1
		// menolak tangent [m,1] yang sah.
		_, _, bdims, err := readNumbers(inputs[1])
		if err != nil {
			return nil, err
		}
		if !sameDims(bdims, dbdims) {
			return nil, errs.ErrGradientShapeMismatch
		}
		rhs = append([]float64(nil), db...)
	}
	if tangents[0] != nil {
		da, _, dadims, err := readNumbers(tangents[0])
		if err != nil {
			return nil, err
		}
		if !sameDims(dadims, adims) {
			return nil, errs.ErrGradientShapeMismatch
		}
		product := denseMatMul(da, m, n, xv, cols)
		if rhs == nil {
			rhs = make([]float64, m*cols)
		}
		for i := range rhs {
			rhs[i] -= product[i]
		}
	}
	if rhs == nil {
		return nil, errs.ErrNoGradient
	}
	// dx = A^+ rhs + (A^T A)^{-1} dA^T r, rhs = dB - dA x, via faktor
	// SVD (bukan persamaan normal): A^+ = V Σ^{-1} U^T dan
	// (A^T A)^{-1} = V Σ^{-2} V^T.
	uValues, sValues, vtValues, err := leastSquaresSVDFactors(inputs[0], m, n)
	if err != nil {
		return nil, fmt.Errorf("least squares gradient requires full column rank: %w", err)
	}
	// Suku 1: V Σ^{-1} U^T rhs.
	utRHS := denseMatMul(denseTranspose(uValues, m, n), n, m, rhs, cols)
	for i := 0; i < n; i++ {
		inv := 1 / sValues[i]
		for c := 0; c < cols; c++ {
			utRHS[i*cols+c] *= inv
		}
	}
	dx := denseMatMul(denseTranspose(vtValues, n, n), n, n, utRHS, cols)
	if tangents[0] != nil {
		bv, _, _, err := readNumbers(inputs[1])
		if err != nil {
			return nil, err
		}
		residual := leastSquaresResidual(av, bv, xv, m, n, cols)
		da, _, _, err := readNumbers(tangents[0])
		if err != nil {
			return nil, err
		}
		dat := denseTranspose(da, m, n)
		contribution := denseMatMul(dat, n, m, residual, cols)
		term2 := leastSquaresNormalInvApply(vtValues, sValues, n, contribution, cols)
		for i := range dx {
			dx[i] += term2[i]
		}
	}
	if len(xdims) == 2 {
		return numberTensor(dt, dx, int64(n), int64(cols))
	}
	return numberTensor(dt, dx, int64(n))
}
