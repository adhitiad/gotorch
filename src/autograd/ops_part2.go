package autograd

import (
	"context"

	"github.com/adhitiad/gotorch/src/errs"
	"github.com/adhitiad/gotorch/src/tensor"
)

// Gt records element-wise greater-than comparison, returning float mask 0/1.
func (t *Tape) Gt(left, right *Variable) (*Variable, error) {
	if t == nil {
		return nil, errs.ErrInvalidArgument
	}
	lv, err := left.Value()
	if err != nil {
		return nil, err
	}
	defer lv.Close()
	rv, err := right.Value()
	if err != nil {
		return nil, err
	}
	defer rv.Close()
	out, err := gtNumberTensors(lv, rv)
	if err != nil {
		return nil, err
	}
	defer out.Close()
	return t.Apply("gt", []*Variable{left, right}, out)
}

// Lt records element-wise less-than comparison, returning float mask 0/1.
func (t *Tape) Lt(left, right *Variable) (*Variable, error) {
	if t == nil {
		return nil, errs.ErrInvalidArgument
	}
	lv, err := left.Value()
	if err != nil {
		return nil, err
	}
	defer lv.Close()
	rv, err := right.Value()
	if err != nil {
		return nil, err
	}
	defer rv.Close()
	out, err := ltNumberTensors(lv, rv)
	if err != nil {
		return nil, err
	}
	defer out.Close()
	return t.Apply("lt", []*Variable{left, right}, out)
}

// Eq records element-wise equality comparison, returning float mask 0/1.
func (t *Tape) Eq(left, right *Variable) (*Variable, error) {
	if t == nil {
		return nil, errs.ErrInvalidArgument
	}
	lv, err := left.Value()
	if err != nil {
		return nil, err
	}
	defer lv.Close()
	rv, err := right.Value()
	if err != nil {
		return nil, err
	}
	defer rv.Close()
	out, err := eqNumberTensors(lv, rv)
	if err != nil {
		return nil, err
	}
	defer out.Close()
	return t.Apply("eq", []*Variable{left, right}, out)
}

func subRecompute(_ context.Context, inputs []*tensor.Tensor) (*tensor.Tensor, error) {
	if len(inputs) != 2 {
		return nil, errs.ErrInvalidArgument
	}
	return subtractNumberTensors(inputs[0], inputs[1])
}

func divRecompute(_ context.Context, inputs []*tensor.Tensor) (*tensor.Tensor, error) {
	if len(inputs) != 2 {
		return nil, errs.ErrInvalidArgument
	}
	return divideNumberTensors(inputs[0], inputs[1])
}

func negRecompute(_ context.Context, inputs []*tensor.Tensor) (*tensor.Tensor, error) {
	if len(inputs) != 1 {
		return nil, errs.ErrInvalidArgument
	}
	return negateNumberTensor(inputs[0])
}

func expRecompute(_ context.Context, inputs []*tensor.Tensor) (*tensor.Tensor, error) {
	if len(inputs) != 1 {
		return nil, errs.ErrInvalidArgument
	}
	return expNumberTensor(inputs[0])
}

func logRecompute(_ context.Context, inputs []*tensor.Tensor) (*tensor.Tensor, error) {
	if len(inputs) != 1 {
		return nil, errs.ErrInvalidArgument
	}
	return logNumberTensor(inputs[0])
}

// Mean records all-elements mean reduction, returning a rank-zero scalar.
func (t *Tape) Mean(input *Variable) (*Variable, error) {
	if t == nil {
		return nil, errs.ErrInvalidArgument
	}
	value, err := input.Value()
	if err != nil {
		return nil, err
	}
	defer value.Close()
	output, err := meanNumberTensor(value)
	if err != nil {
		return nil, err
	}
	defer output.Close()
	return t.Apply("mean", []*Variable{input}, output)
}

func meanRecompute(_ context.Context, inputs []*tensor.Tensor) (*tensor.Tensor, error) {
	if len(inputs) != 1 {
		return nil, errs.ErrInvalidArgument
	}
	return meanNumberTensor(inputs[0])
}

// SumAxis records sum reduction along a single axis.
func (t *Tape) SumAxis(input *Variable, axis int, keepDims bool) (*Variable, error) {
	if t == nil {
		return nil, errs.ErrInvalidArgument
	}
	value, err := input.Value()
	if err != nil {
		return nil, err
	}
	defer value.Close()
	output, err := reduceAxisNumberTensor(value, axis, keepDims, false)
	if err != nil {
		return nil, err
	}
	defer output.Close()
	op := Operation{
		Name: "sum_axis",
		Backward: func(_ context.Context, gradOutput *tensor.Tensor, inputs []*tensor.Tensor, _ *tensor.Tensor) ([]*tensor.Tensor, error) {
			if len(inputs) != 1 {
				return nil, errs.ErrInvalidArgument
			}
			g, err := expandAxisGradient(gradOutput, inputs[0], axis, keepDims, false)
			if err != nil {
				return nil, err
			}
			return []*tensor.Tensor{g}, nil
		},
		Forward: func(_ context.Context, _ []*tensor.Tensor, tangents []*tensor.Tensor, _ *tensor.Tensor) (*tensor.Tensor, error) {
			if len(tangents) != 1 || tangents[0] == nil {
				return nil, errs.ErrNoGradient
			}
			return reduceAxisNumberTensor(tangents[0], axis, keepDims, false)
		},
		Recompute: func(_ context.Context, inputs []*tensor.Tensor) (*tensor.Tensor, error) {
			if len(inputs) != 1 {
				return nil, errs.ErrInvalidArgument
			}
			return reduceAxisNumberTensor(inputs[0], axis, keepDims, false)
		},
		GraphForward: func(g *Tape, inputs []*Variable) (*Variable, error) {
			if len(inputs) != 1 {
				return nil, errs.ErrInvalidArgument
			}
			return g.SumAxis(inputs[0], axis, keepDims)
		},
		GraphBackward: func(g *Tape, grad *Variable, inputs []*Variable) ([]*Variable, error) {
			if len(inputs) != 1 {
				return nil, errs.ErrInvalidArgument
			}
			out, err := graphReduceAxisRule(g, grad, inputs[0], []int{axis}, keepDims, false)
			if err != nil {
				return nil, err
			}
			return []*Variable{out}, nil
		},
	}
	return t.applyOperation(op, []*Variable{input}, output)
}

// MeanAxis records mean reduction along a single axis.
func (t *Tape) MeanAxis(input *Variable, axis int, keepDims bool) (*Variable, error) {
	return t.MeanAxes(input, []int{axis}, keepDims)
}

// SumAxes records sum reduction along one or more axes. If axes is empty, all
// axes are reduced. keepDims preserves reduced axes as size 1.
func (t *Tape) SumAxes(input *Variable, axes []int, keepDims bool) (*Variable, error) {
	if t == nil {
		return nil, errs.ErrInvalidArgument
	}
	value, err := input.Value()
	if err != nil {
		return nil, err
	}
	defer value.Close()
	axesCopy := append([]int(nil), axes...)
	output, err := reduceAxesNumberTensor(value, axesCopy, keepDims, false)
	if err != nil {
		return nil, err
	}
	defer output.Close()
	op := Operation{
		Name: "sum_axes",
		Backward: func(_ context.Context, gradOutput *tensor.Tensor, inputs []*tensor.Tensor, _ *tensor.Tensor) ([]*tensor.Tensor, error) {
			if len(inputs) != 1 {
				return nil, errs.ErrInvalidArgument
			}
			g, err := expandAxesGradient(gradOutput, inputs[0], axesCopy, keepDims, false)
			if err != nil {
				return nil, err
			}
			return []*tensor.Tensor{g}, nil
		},
		Forward: func(_ context.Context, _ []*tensor.Tensor, tangents []*tensor.Tensor, _ *tensor.Tensor) (*tensor.Tensor, error) {
			if len(tangents) != 1 || tangents[0] == nil {
				return nil, errs.ErrNoGradient
			}
			return reduceAxesNumberTensor(tangents[0], axesCopy, keepDims, false)
		},
		Recompute: func(_ context.Context, inputs []*tensor.Tensor) (*tensor.Tensor, error) {
			if len(inputs) != 1 {
				return nil, errs.ErrInvalidArgument
			}
			return reduceAxesNumberTensor(inputs[0], axesCopy, keepDims, false)
		},
		GraphForward: func(g *Tape, inputs []*Variable) (*Variable, error) {
			if len(inputs) != 1 {
				return nil, errs.ErrInvalidArgument
			}
			return g.SumAxes(inputs[0], axesCopy, keepDims)
		},
		GraphBackward: func(g *Tape, grad *Variable, inputs []*Variable) ([]*Variable, error) {
			if len(inputs) != 1 {
				return nil, errs.ErrInvalidArgument
			}
			out, err := graphReduceAxisRule(g, grad, inputs[0], axesCopy, keepDims, false)
			if err != nil {
				return nil, err
			}
			return []*Variable{out}, nil
		},
	}
	return t.applyOperation(op, []*Variable{input}, output)
}

// MeanAxes records mean reduction along one or more axes. If axes is empty, all
// axes are reduced. keepDims preserves reduced axes as size 1. Denominator is
// the product of reduced axis sizes.
func (t *Tape) MeanAxes(input *Variable, axes []int, keepDims bool) (*Variable, error) {
	if t == nil {
		return nil, errs.ErrInvalidArgument
	}
	value, err := input.Value()
	if err != nil {
		return nil, err
	}
	defer value.Close()
	axesCopy := append([]int(nil), axes...)
	output, err := reduceAxesNumberTensor(value, axesCopy, keepDims, true)
	if err != nil {
		return nil, err
	}
	defer output.Close()
	op := Operation{
		Name: "mean_axes",
		Backward: func(_ context.Context, gradOutput *tensor.Tensor, inputs []*tensor.Tensor, _ *tensor.Tensor) ([]*tensor.Tensor, error) {
			if len(inputs) != 1 {
				return nil, errs.ErrInvalidArgument
			}
			g, err := expandAxesGradient(gradOutput, inputs[0], axesCopy, keepDims, true)
			if err != nil {
				return nil, err
			}
			return []*tensor.Tensor{g}, nil
		},
		Forward: func(_ context.Context, _ []*tensor.Tensor, tangents []*tensor.Tensor, _ *tensor.Tensor) (*tensor.Tensor, error) {
			if len(tangents) != 1 || tangents[0] == nil {
				return nil, errs.ErrNoGradient
			}
			return reduceAxesNumberTensor(tangents[0], axesCopy, keepDims, true)
		},
		Recompute: func(_ context.Context, inputs []*tensor.Tensor) (*tensor.Tensor, error) {
			if len(inputs) != 1 {
				return nil, errs.ErrInvalidArgument
			}
			return reduceAxesNumberTensor(inputs[0], axesCopy, keepDims, true)
		},
		GraphForward: func(g *Tape, inputs []*Variable) (*Variable, error) {
			if len(inputs) != 1 {
				return nil, errs.ErrInvalidArgument
			}
			return g.MeanAxes(inputs[0], axesCopy, keepDims)
		},
		GraphBackward: func(g *Tape, grad *Variable, inputs []*Variable) ([]*Variable, error) {
			if len(inputs) != 1 {
				return nil, errs.ErrInvalidArgument
			}
			out, err := graphReduceAxisRule(g, grad, inputs[0], axesCopy, keepDims, true)
			if err != nil {
				return nil, err
			}
			return []*Variable{out}, nil
		},
	}
	return t.applyOperation(op, []*Variable{input}, output)
}

// MatMul records matrix multiplication for rank-2 tensors.
func (t *Tape) MatMul(left, right *Variable) (*Variable, error) {
	if t == nil {
		return nil, errs.ErrInvalidArgument
	}
	leftValue, err := left.Value()
	if err != nil {
		return nil, err
	}
	defer leftValue.Close()
	rightValue, err := right.Value()
	if err != nil {
		return nil, err
	}
	defer rightValue.Close()
	output, err := matmulNumberTensors(leftValue, rightValue)
	if err != nil {
		return nil, err
	}
	defer output.Close()
	return t.Apply("matmul", []*Variable{left, right}, output)
}

func matmulRecompute(_ context.Context, inputs []*tensor.Tensor) (*tensor.Tensor, error) {
	if len(inputs) != 2 {
		return nil, errs.ErrInvalidArgument
	}
	return matmulNumberTensors(inputs[0], inputs[1])
}

func reluRecompute(_ context.Context, inputs []*tensor.Tensor) (*tensor.Tensor, error) {
	if len(inputs) != 1 {
		return nil, errs.ErrInvalidArgument
	}
	return reluNumberTensor(inputs[0])
}
func absRecompute(_ context.Context, inputs []*tensor.Tensor) (*tensor.Tensor, error) {
	if len(inputs) != 1 {
		return nil, errs.ErrInvalidArgument
	}
	return absNumberTensor(inputs[0])
}
func sqrtRecompute(_ context.Context, inputs []*tensor.Tensor) (*tensor.Tensor, error) {
	if len(inputs) != 1 {
		return nil, errs.ErrInvalidArgument
	}
	return sqrtNumberTensor(inputs[0])
}
