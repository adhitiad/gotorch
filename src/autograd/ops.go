package autograd

import (
	"context"

	"github.com/adhitiad/gotorch/src/errs"
	"github.com/adhitiad/gotorch/src/tensor"
)

func builtinOperations() []Operation {
	return []Operation{
		{Name: "add", Backward: addBackward, Forward: addForward, Recompute: addRecompute},
		{Name: "sub", Backward: subBackward, Forward: subForward, Recompute: subRecompute},
		{Name: "mul", Backward: mulBackward, Forward: mulForward, Recompute: mulRecompute},
		{Name: "div", Backward: divBackward, Forward: divForward, Recompute: divRecompute},
		{Name: "neg", Backward: negBackward, Forward: negForward, Recompute: negRecompute},
		{Name: "exp", Backward: expBackward, Forward: expForward, Recompute: expRecompute},
		{Name: "log", Backward: logBackward, Forward: logForward, Recompute: logRecompute},
		{Name: "sum", Backward: sumBackward, Forward: sumForward, Recompute: sumRecompute},
		{Name: "mean", Backward: meanBackward, Forward: meanForward, Recompute: meanRecompute},
		{Name: "matmul", Backward: matmulBackward, Forward: matmulForward, Recompute: matmulRecompute},
	}
}

// Add records element-wise addition. The initial P2 primitive requires equal
// shapes and dtypes; broadcasted arithmetic is intentionally left to a later
// compute/API task so its gradient reduction semantics can be designed once.
func (t *Tape) Add(left, right *Variable) (*Variable, error) {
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
	output, err := addNumberTensors(leftValue, rightValue)
	if err != nil {
		return nil, err
	}
	defer output.Close()
	return t.Apply("add", []*Variable{left, right}, output)
}

// Mul records element-wise multiplication for equal-shaped float32/float64 tensors.
func (t *Tape) Mul(left, right *Variable) (*Variable, error) {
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
	output, err := multiplyNumberTensors(leftValue, rightValue)
	if err != nil {
		return nil, err
	}
	defer output.Close()
	return t.Apply("mul", []*Variable{left, right}, output)
}

// Sum records a reduction over every input element and returns a rank-zero scalar.
func (t *Tape) Sum(input *Variable) (*Variable, error) {
	if t == nil {
		return nil, errs.ErrInvalidArgument
	}
	value, err := input.Value()
	if err != nil {
		return nil, err
	}
	defer value.Close()
	output, err := sumNumberTensor(value)
	if err != nil {
		return nil, err
	}
	defer output.Close()
	return t.Apply("sum", []*Variable{input}, output)
}

// addRecompute recomputes the forward output of the "add" operation from its
// two input values. Used by activation checkpointing.
func addRecompute(_ context.Context, inputs []*tensor.Tensor) (*tensor.Tensor, error) {
	if len(inputs) != 2 {
		return nil, errs.ErrInvalidArgument
	}
	return addNumberTensors(inputs[0], inputs[1])
}

// mulRecompute recomputes the forward output of the "mul" operation from its
// two input values. Used by activation checkpointing.
func mulRecompute(_ context.Context, inputs []*tensor.Tensor) (*tensor.Tensor, error) {
	if len(inputs) != 2 {
		return nil, errs.ErrInvalidArgument
	}
	return multiplyNumberTensors(inputs[0], inputs[1])
}

// sumRecompute recomputes the forward output of the "sum" operation from its
// input value. Used by activation checkpointing.
func sumRecompute(_ context.Context, inputs []*tensor.Tensor) (*tensor.Tensor, error) {
	if len(inputs) != 1 {
		return nil, errs.ErrInvalidArgument
	}
	return sumNumberTensor(inputs[0])
}

// Sub records element-wise subtraction. Shapes and dtypes must match exactly.
func (t *Tape) Sub(left, right *Variable) (*Variable, error) {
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
	output, err := subtractNumberTensors(leftValue, rightValue)
	if err != nil {
		return nil, err
	}
	defer output.Close()
	return t.Apply("sub", []*Variable{left, right}, output)
}

// Div records element-wise division. Shapes and dtypes must match exactly;
// zero denominator returns an error.
func (t *Tape) Div(left, right *Variable) (*Variable, error) {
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
	output, err := divideNumberTensors(leftValue, rightValue)
	if err != nil {
		return nil, err
	}
	defer output.Close()
	return t.Apply("div", []*Variable{left, right}, output)
}

// Neg records element-wise negation.
func (t *Tape) Neg(input *Variable) (*Variable, error) {
	if t == nil {
		return nil, errs.ErrInvalidArgument
	}
	value, err := input.Value()
	if err != nil {
		return nil, err
	}
	defer value.Close()
	output, err := negateNumberTensor(value)
	if err != nil {
		return nil, err
	}
	defer output.Close()
	return t.Apply("neg", []*Variable{input}, output)
}

// Exp records element-wise exponential.
func (t *Tape) Exp(input *Variable) (*Variable, error) {
	if t == nil {
		return nil, errs.ErrInvalidArgument
	}
	value, err := input.Value()
	if err != nil {
		return nil, err
	}
	defer value.Close()
	output, err := expNumberTensor(value)
	if err != nil {
		return nil, err
	}
	defer output.Close()
	return t.Apply("exp", []*Variable{input}, output)
}

// Log records element-wise natural logarithm. Input values must be > 0.
func (t *Tape) Log(input *Variable) (*Variable, error) {
	if t == nil {
		return nil, errs.ErrInvalidArgument
	}
	value, err := input.Value()
	if err != nil {
		return nil, err
	}
	defer value.Close()
	output, err := logNumberTensor(value)
	if err != nil {
		return nil, err
	}
	defer output.Close()
	return t.Apply("log", []*Variable{input}, output)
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

// Reshape records a reshape to newShape. Numel must match. Backward reshapes gradient to input shape.
func (t *Tape) Reshape(input *Variable, newShape ...int64) (*Variable, error) {
	if t == nil {
		return nil, errs.ErrInvalidArgument
	}
	value, err := input.Value()
	if err != nil {
		return nil, err
	}
	defer value.Close()
	out, err := reshapeNumberTensor(value, append([]int64(nil), newShape...))
	if err != nil {
		return nil, err
	}
	defer out.Close()
	inMeta, err := value.Metadata()
	if err != nil {
		return nil, err
	}
	oldShape := inMeta.Shape().Dims()
	op := Operation{
		Name: "reshape",
		Backward: func(_ context.Context, gradOutput *tensor.Tensor, _ []*tensor.Tensor, _ *tensor.Tensor) ([]*tensor.Tensor, error) {
			g, err := reshapeNumberTensor(gradOutput, oldShape)
			if err != nil {
				return nil, err
			}
			return []*tensor.Tensor{g}, nil
		},
		Forward: func(_ context.Context, _ []*tensor.Tensor, tangents []*tensor.Tensor, _ *tensor.Tensor) (*tensor.Tensor, error) {
			if len(tangents) != 1 || tangents[0] == nil {
				return nil, errs.ErrNoGradient
			}
			return reshapeNumberTensor(tangents[0], newShape)
		},
		Recompute: func(_ context.Context, inputs []*tensor.Tensor) (*tensor.Tensor, error) {
			if len(inputs) != 1 {
				return nil, errs.ErrInvalidArgument
			}
			return reshapeNumberTensor(inputs[0], newShape)
		},
	}
	return t.applyOperation(op, []*Variable{input}, out)
}

// View is an alias of Reshape in the tape snapshot model. It returns a reshaped
// Variable; values are copied snapshots, not storage aliases.
func (t *Tape) View(input *Variable, newShape ...int64) (*Variable, error) {
	return t.Reshape(input, newShape...)
}

// Transpose records an axis permutation. Backward applies inverse permutation.
func (t *Tape) Transpose(input *Variable, axes ...int) (*Variable, error) {
	if t == nil {
		return nil, errs.ErrInvalidArgument
	}
	value, err := input.Value()
	if err != nil {
		return nil, err
	}
	defer value.Close()
	axesCopy := append([]int(nil), axes...)
	out, err := transposeNumberTensor(value, axesCopy)
	if err != nil {
		return nil, err
	}
	defer out.Close()
	inv := inverseAxes(axesCopy)
	op := Operation{
		Name: "transpose",
		Backward: func(_ context.Context, gradOutput *tensor.Tensor, _ []*tensor.Tensor, _ *tensor.Tensor) ([]*tensor.Tensor, error) {
			g, err := transposeNumberTensor(gradOutput, inv)
			if err != nil {
				return nil, err
			}
			return []*tensor.Tensor{g}, nil
		},
		Forward: func(_ context.Context, _ []*tensor.Tensor, tangents []*tensor.Tensor, _ *tensor.Tensor) (*tensor.Tensor, error) {
			if len(tangents) != 1 || tangents[0] == nil {
				return nil, errs.ErrNoGradient
			}
			return transposeNumberTensor(tangents[0], axesCopy)
		},
		Recompute: func(_ context.Context, inputs []*tensor.Tensor) (*tensor.Tensor, error) {
			if len(inputs) != 1 {
				return nil, errs.ErrInvalidArgument
			}
			return transposeNumberTensor(inputs[0], axesCopy)
		},
	}
	return t.applyOperation(op, []*Variable{input}, out)
}
