package autograd

import (
	"context"
	"fmt"

	"github.com/adhitiad/gotorch/src/errs"
	"github.com/adhitiad/gotorch/src/linalg"
	"github.com/adhitiad/gotorch/src/tensor"
)

// Solve records a linear solve A x = b untuk A rank-2 persegi dan b rank-1/2.
func (t *Tape) Solve(a, b *Variable) (*Variable, error) {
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
	output, err := linalg.Solve(aValue, bValue)
	if err != nil {
		return nil, err
	}
	defer output.Close()
	return t.Apply("solve", []*Variable{a, b}, output)
}

func solveRecompute(_ context.Context, inputs []*tensor.Tensor) (*tensor.Tensor, error) {
	if len(inputs) != 2 {
		return nil, errs.ErrInvalidArgument
	}
	return linalg.Solve(inputs[0], inputs[1])
}

func solveBackward(_ context.Context, gradOutput *tensor.Tensor, inputs []*tensor.Tensor, output *tensor.Tensor) ([]*tensor.Tensor, error) {
	if len(inputs) != 2 || output == nil {
		return nil, errs.ErrInvalidArgument
	}
	aT, err := transpose2DNumberTensor(inputs[0])
	if err != nil {
		return nil, err
	}
	defer aT.Close()
	gradB, err := linalg.Solve(aT, gradOutput)
	if err != nil {
		return nil, err
	}
	meta, err := output.Metadata()
	if err != nil {
		_ = gradB.Close()
		return nil, err
	}
	var gradA *tensor.Tensor
	if meta.Shape().Rank() == 1 {
		outer, err := linalg.Outer(gradB, output)
		if err != nil {
			_ = gradB.Close()
			return nil, err
		}
		gradA, err = negateNumberTensor(outer)
		_ = outer.Close()
		if err != nil {
			_ = gradB.Close()
			return nil, err
		}
	} else if meta.Shape().Rank() == 2 {
		xT, err := transpose2DNumberTensor(output)
		if err != nil {
			_ = gradB.Close()
			return nil, err
		}
		prod, err := linalg.MatMul(gradB, xT)
		_ = xT.Close()
		if err != nil {
			_ = gradB.Close()
			return nil, err
		}
		gradA, err = negateNumberTensor(prod)
		_ = prod.Close()
		if err != nil {
			_ = gradB.Close()
			return nil, err
		}
	} else {
		_ = gradB.Close()
		return nil, fmt.Errorf("%w: solve output must be rank-1/2", errs.ErrInvalidShape)
	}
	if err != nil {
		_ = gradB.Close()
		return nil, err
	}
	return []*tensor.Tensor{gradA, gradB}, nil
}

func solveForward(_ context.Context, inputs []*tensor.Tensor, tangents []*tensor.Tensor, output *tensor.Tensor) (*tensor.Tensor, error) {
	if len(inputs) != 2 || len(tangents) != 2 || output == nil {
		return nil, errs.ErrInvalidArgument
	}
	var rhs *tensor.Tensor
	ownedRHS := false
	if tangents[1] != nil {
		rhs = tangents[1]
	}
	if tangents[0] != nil {
		meta, err := output.Metadata()
		if err != nil {
			return nil, err
		}
		var prod *tensor.Tensor
		if meta.Shape().Rank() == 1 {
			prod, err = linalg.MatVec(tangents[0], output)
		} else if meta.Shape().Rank() == 2 {
			prod, err = linalg.MatMul(tangents[0], output)
		} else {
			return nil, fmt.Errorf("%w: solve output must be rank-1/2", errs.ErrInvalidShape)
		}
		if err != nil {
			return nil, err
		}
		term, err := negateNumberTensor(prod)
		_ = prod.Close()
		if err != nil {
			return nil, err
		}
		if rhs == nil {
			rhs = term
			ownedRHS = true
		} else {
			combined, err := addNumberTensors(rhs, term)
			_ = term.Close()
			if err != nil {
				return nil, err
			}
			rhs = combined
			ownedRHS = true
		}
	}
	if rhs == nil {
		return nil, errs.ErrNoGradient
	}
	result, err := linalg.Solve(inputs[0], rhs)
	if ownedRHS {
		_ = rhs.Close()
	}
	return result, err
}
