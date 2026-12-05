package autograd

import (
	"context"
	"fmt"

	"github.com/adhitiad/gotorch/src/dtype"
	"github.com/adhitiad/gotorch/src/errs"
	"github.com/adhitiad/gotorch/src/linalg"
	"github.com/adhitiad/gotorch/src/tensor"
)

// LU records P*A = L*U untuk A persegi. L unit lower, U upper, dan P adalah
// permutasi tanpa gradien (leaf requiresGrad=false). Gradient hanya didukung
// untuk A persegi non-singular; P diperlakukan piecewise constant.
func (t *Tape) LU(a *Variable) (l, u, p *Variable, err error) {
	if t == nil {
		return nil, nil, nil, errs.ErrInvalidArgument
	}
	value, err := a.Value()
	if err != nil {
		return nil, nil, nil, err
	}
	defer value.Close()
	lt, ut, pt, err := linalg.LU(value)
	if err != nil {
		return nil, nil, nil, err
	}
	defer lt.Close()
	defer ut.Close()
	defer pt.Close()
	p, err = t.NewVariable(pt, false)
	if err != nil {
		return nil, nil, nil, err
	}
	lOp := Operation{
		Name:     "lu_l",
		Backward: luLBackward,
		Forward:  luLForward,
		Recompute: func(_ context.Context, inputs []*tensor.Tensor) (*tensor.Tensor, error) {
			if len(inputs) != 1 {
				return nil, errs.ErrInvalidArgument
			}
			lv, _, _, err := linalg.LU(inputs[0])
			return lv, err
		},
	}
	l, err = t.applyOperation(lOp, []*Variable{a}, lt)
	if err != nil {
		return nil, nil, nil, err
	}
	uOp := Operation{
		Name:     "lu_u",
		Backward: luUBackward,
		Forward:  luUForward,
		Recompute: func(_ context.Context, inputs []*tensor.Tensor) (*tensor.Tensor, error) {
			if len(inputs) != 1 {
				return nil, errs.ErrInvalidArgument
			}
			_, uv, _, err := linalg.LU(inputs[0])
			return uv, err
		},
	}
	u, err = t.applyOperation(uOp, []*Variable{a}, ut)
	if err != nil {
		return nil, nil, nil, err
	}
	return l, u, p, nil
}

// luDecomposition mengambil ulang faktor LU persegi dan permutation matrix P.
func luDecomposition(input *tensor.Tensor) (l, u []float64, perm []int, dt dtype.DType, n int, err error) {
	lt, ut, pt, err := linalg.LU(input)
	if err != nil {
		return nil, nil, nil, dtype.Invalid, 0, err
	}
	defer lt.Close()
	defer ut.Close()
	defer pt.Close()
	lv, dt, ldims, err := readNumbers(lt)
	if err != nil {
		return nil, nil, nil, dtype.Invalid, 0, err
	}
	uv, _, udims, err := readNumbers(ut)
	if err != nil {
		return nil, nil, nil, dtype.Invalid, 0, err
	}
	pv, _, pdims, err := readNumbers(pt)
	if err != nil {
		return nil, nil, nil, dtype.Invalid, 0, err
	}
	if len(ldims) != 2 || ldims[0] != ldims[1] || udims[0] != ldims[0] || pdims[0] != ldims[0] {
		return nil, nil, nil, dtype.Invalid, 0, fmt.Errorf("%w: differentiable LU requires a square matrix", errs.ErrInvalidShape)
	}
	n = int(ldims[0])
	perm = make([]int, n)
	for i := 0; i < n; i++ {
		found := false
		for j := 0; j < n; j++ {
			if pv[i*n+j] == 1 {
				perm[i] = j
				found = true
				break
			}
		}
		if !found {
			return nil, nil, nil, dtype.Invalid, 0, errs.ErrInvalidState
		}
	}
	return lv, uv, perm, dt, n, nil
}

// luAdjoint menghitung P^T L^{-T} C U^{-T}.
func luAdjoint(c, l, u []float64, perm []int, n int) ([]float64, error) {
	ct := denseTranspose(c, n, n)
	z, err := solveUpperDense(u, n, ct, n)
	if err != nil {
		return nil, err
	}
	y := denseTranspose(z, n, n)
	x, err := solveUpperDense(denseTranspose(l, n, n), n, y, n)
	if err != nil {
		return nil, err
	}
	out := make([]float64, n*n)
	for i := 0; i < n; i++ {
		copy(out[perm[i]*n:(perm[i]+1)*n], x[i*n:(i+1)*n])
	}
	return out, nil
}

func luLBackward(_ context.Context, gradOutput *tensor.Tensor, inputs []*tensor.Tensor, _ *tensor.Tensor) ([]*tensor.Tensor, error) {
	if len(inputs) != 1 {
		return nil, errs.ErrInvalidArgument
	}
	l, u, perm, dt, n, err := luDecomposition(inputs[0])
	if err != nil {
		return nil, err
	}
	gv, _, gdims, err := readNumbers(gradOutput)
	if err != nil {
		return nil, err
	}
	if !sameDims(gdims, []int64{int64(n), int64(n)}) {
		return nil, errs.ErrGradientShapeMismatch
	}
	lt := denseTranspose(l, n, n)
	c := strictLower(denseMatMul(lt, n, n, gv, n), n)
	grad, err := luAdjoint(c, l, u, perm, n)
	if err != nil {
		return nil, err
	}
	gradTensor, err := numberTensor(dt, grad, int64(n), int64(n))
	if err != nil {
		return nil, err
	}
	return []*tensor.Tensor{gradTensor}, nil
}

func luUBackward(_ context.Context, gradOutput *tensor.Tensor, inputs []*tensor.Tensor, _ *tensor.Tensor) ([]*tensor.Tensor, error) {
	if len(inputs) != 1 {
		return nil, errs.ErrInvalidArgument
	}
	l, u, perm, dt, n, err := luDecomposition(inputs[0])
	if err != nil {
		return nil, err
	}
	gv, _, gdims, err := readNumbers(gradOutput)
	if err != nil {
		return nil, err
	}
	if !sameDims(gdims, []int64{int64(n), int64(n)}) {
		return nil, errs.ErrGradientShapeMismatch
	}
	c := upperPart(denseMatMul(gv, n, n, denseTranspose(u, n, n), n), n)
	grad, err := luAdjoint(c, l, u, perm, n)
	if err != nil {
		return nil, err
	}
	gradTensor, err := numberTensor(dt, grad, int64(n), int64(n))
	if err != nil {
		return nil, err
	}
	return []*tensor.Tensor{gradTensor}, nil
}

// luTangent menghitung M = L^{-1} P dA U^{-1}.
func luTangent(da, l, u []float64, perm []int, n int) ([]float64, error) {
	pa := make([]float64, n*n)
	for i := 0; i < n; i++ {
		copy(pa[i*n:(i+1)*n], da[perm[i]*n:(perm[i]+1)*n])
	}
	m1, err := solveLowerUnitDense(l, n, pa, n)
	if err != nil {
		return nil, err
	}
	m1t := denseTranspose(m1, n, n)
	mt, err := solveUpperDense(u, n, m1t, n)
	if err != nil {
		return nil, err
	}
	return denseTranspose(mt, n, n), nil
}

func luLForward(_ context.Context, inputs []*tensor.Tensor, tangents []*tensor.Tensor, _ *tensor.Tensor) (*tensor.Tensor, error) {
	if len(inputs) != 1 || len(tangents) != 1 || tangents[0] == nil {
		return nil, errs.ErrNoGradient
	}
	l, u, perm, dt, n, err := luDecomposition(inputs[0])
	if err != nil {
		return nil, err
	}
	da, _, dadims, err := readNumbers(tangents[0])
	if err != nil {
		return nil, err
	}
	if !sameDims(dadims, []int64{int64(n), int64(n)}) {
		return nil, errs.ErrGradientShapeMismatch
	}
	m, err := luTangent(da, l, u, perm, n)
	if err != nil {
		return nil, err
	}
	dl := denseMatMul(l, n, n, strictLower(m, n), n)
	return numberTensor(dt, dl, int64(n), int64(n))
}

func luUForward(_ context.Context, inputs []*tensor.Tensor, tangents []*tensor.Tensor, _ *tensor.Tensor) (*tensor.Tensor, error) {
	if len(inputs) != 1 || len(tangents) != 1 || tangents[0] == nil {
		return nil, errs.ErrNoGradient
	}
	l, u, perm, dt, n, err := luDecomposition(inputs[0])
	if err != nil {
		return nil, err
	}
	da, _, dadims, err := readNumbers(tangents[0])
	if err != nil {
		return nil, err
	}
	if !sameDims(dadims, []int64{int64(n), int64(n)}) {
		return nil, errs.ErrGradientShapeMismatch
	}
	m, err := luTangent(da, l, u, perm, n)
	if err != nil {
		return nil, err
	}
	du := denseMatMul(upperPart(m, n), n, n, u, n)
	return numberTensor(dt, du, int64(n), int64(n))
}
