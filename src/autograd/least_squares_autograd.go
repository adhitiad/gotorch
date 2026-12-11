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

// leastSquaresNormal memvalidasi A (m x n) dan menghitung A^T A.
func leastSquaresNormal(a []float64, m, n int) []float64 {
	at := denseTranspose(a, m, n)
	return denseMatMul(at, n, m, a, n)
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
	normal := leastSquaresNormal(av, m, n)
	z, err := solveDense(normal, n, gx, cols)
	if err != nil {
		return nil, fmt.Errorf("least squares gradient requires full column rank: %w", err)
	}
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
		bdims := []int64{int64(m)}
		if cols > 1 {
			bdims = []int64{int64(m), int64(cols)}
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
	at := denseTranspose(av, m, n)
	normalRHS := denseMatMul(at, n, m, rhs, cols)
	if tangents[0] != nil {
		// dx = N^{-1}[A^T db + dA^T r - A^T dA x], dengan r = b - A x.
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
		for i := range normalRHS {
			normalRHS[i] += contribution[i]
		}
	}
	normal := denseMatMul(at, n, m, av, n)
	dx, err := solveDense(normal, n, normalRHS, cols)
	if err != nil {
		return nil, fmt.Errorf("least squares gradient requires full column rank: %w", err)
	}
	if len(xdims) == 2 {
		return numberTensor(dt, dx, int64(n), int64(cols))
	}
	return numberTensor(dt, dx, int64(n))
}
