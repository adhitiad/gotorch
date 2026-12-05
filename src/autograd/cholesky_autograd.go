package autograd

import (
	"context"
	"fmt"

	"github.com/adhitiad/gotorch/src/errs"
	"github.com/adhitiad/gotorch/src/linalg"
	"github.com/adhitiad/gotorch/src/tensor"
)

// Cholesky records the lower Cholesky factor L of a symmetric positive-definite
// A, so that A = L*L^T. Gradien terhadap A disimetriskan.
func (t *Tape) Cholesky(a *Variable) (*Variable, error) {
	if t == nil {
		return nil, errs.ErrInvalidArgument
	}
	value, err := a.Value()
	if err != nil {
		return nil, err
	}
	defer value.Close()
	out, err := linalg.Cholesky(value)
	if err != nil {
		return nil, err
	}
	defer out.Close()
	op := Operation{
		Name:     "cholesky",
		Backward: choleskyBackward,
		Forward:  choleskyForward,
		Recompute: func(_ context.Context, inputs []*tensor.Tensor) (*tensor.Tensor, error) {
			if len(inputs) != 1 {
				return nil, errs.ErrInvalidArgument
			}
			return linalg.Cholesky(inputs[0])
		},
	}
	return t.applyOperation(op, []*Variable{a}, out)
}

func choleskyBackward(_ context.Context, gradOutput *tensor.Tensor, _ []*tensor.Tensor, output *tensor.Tensor) ([]*tensor.Tensor, error) {
	if output == nil {
		return nil, errs.ErrInvalidArgument
	}
	lv, dt, dims, err := readNumbers(output)
	if err != nil {
		return nil, err
	}
	if len(dims) != 2 || dims[0] != dims[1] {
		return nil, fmt.Errorf("%w: cholesky output must be square", errs.ErrInvalidShape)
	}
	n := int(dims[0])
	gv, _, gdims, err := readNumbers(gradOutput)
	if err != nil {
		return nil, err
	}
	if !sameDims(gdims, dims) {
		return nil, errs.ErrGradientShapeMismatch
	}
	lt := denseTranspose(lv, n, n)
	s := denseMatMul(lt, n, n, gv, n)
	x, err := solveUpperDense(lt, n, trilHalfDiag(s, n), n)
	if err != nil {
		return nil, err
	}
	xt := denseTranspose(x, n, n)
	yt, err := solveUpperDense(lt, n, xt, n)
	if err != nil {
		return nil, err
	}
	grad := symmetrize(denseTranspose(yt, n, n), n)
	gradTensor, err := numberTensor(dt, grad, int64(n), int64(n))
	if err != nil {
		return nil, err
	}
	return []*tensor.Tensor{gradTensor}, nil
}

func choleskyForward(_ context.Context, _ []*tensor.Tensor, tangents []*tensor.Tensor, output *tensor.Tensor) (*tensor.Tensor, error) {
	if len(tangents) != 1 || tangents[0] == nil || output == nil {
		return nil, errs.ErrNoGradient
	}
	lv, dt, dims, err := readNumbers(output)
	if err != nil {
		return nil, err
	}
	n := int(dims[0])
	da, _, dadims, err := readNumbers(tangents[0])
	if err != nil {
		return nil, err
	}
	if !sameDims(dadims, dims) {
		return nil, errs.ErrGradientShapeMismatch
	}
	m, err := solveLowerUnitDense(lv, n, da, n)
	if err != nil {
		return nil, err
	}
	mt := denseTranspose(m, n, n)
	zt, err := solveLowerUnitDense(lv, n, mt, n)
	if err != nil {
		return nil, err
	}
	z := denseTranspose(zt, n, n)
	dl := denseMatMul(lv, n, n, trilHalfDiag(z, n), n)
	return numberTensor(dt, dl, int64(n), int64(n))
}
