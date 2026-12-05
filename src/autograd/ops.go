package autograd

import (
	"context"

	"github.com/adhitiad/gotorch/src/errs"
	"github.com/adhitiad/gotorch/src/tensor"
)

func builtinOperations() []Operation {
	return []Operation{
		{Name: "add", Backward: addBackward, Forward: addForward, Recompute: addRecompute, GraphForward: graphForwardBinary((*Tape).Add), GraphBackward: graphAddRule},
		{Name: "sub", Backward: subBackward, Forward: subForward, Recompute: subRecompute, GraphForward: graphForwardBinary((*Tape).Sub), GraphBackward: graphSubRule},
		{Name: "mul", Backward: mulBackward, Forward: mulForward, Recompute: mulRecompute, GraphForward: graphForwardBinary((*Tape).Mul), GraphBackward: graphMulRule},
		{Name: "div", Backward: divBackward, Forward: divForward, Recompute: divRecompute, GraphForward: graphForwardBinary((*Tape).Div), GraphBackward: graphDivRule},
		{Name: "neg", Backward: negBackward, Forward: negForward, Recompute: negRecompute, GraphForward: graphForwardUnary((*Tape).Neg), GraphBackward: graphNegRule},
		{Name: "exp", Backward: expBackward, Forward: expForward, Recompute: expRecompute, GraphForward: graphForwardUnary((*Tape).Exp), GraphBackward: graphExpRule},
		{Name: "log", Backward: logBackward, Forward: logForward, Recompute: logRecompute, GraphForward: graphForwardUnary((*Tape).Log), GraphBackward: graphLogRule},
		{Name: "sum", Backward: sumBackward, Forward: sumForward, Recompute: sumRecompute, GraphForward: graphForwardUnary((*Tape).Sum), GraphBackward: graphSumRule},
		{Name: "mean", Backward: meanBackward, Forward: meanForward, Recompute: meanRecompute, GraphForward: graphForwardUnary((*Tape).Mean), GraphBackward: graphMeanRule},
		{Name: "matmul", Backward: matmulBackward, Forward: matmulForward, Recompute: matmulRecompute, GraphForward: graphForwardBinary((*Tape).MatMul), GraphBackward: graphMatMulRule},
		{Name: "solve", Backward: solveBackward, Forward: solveForward, Recompute: solveRecompute},
		{Name: "relu", Backward: reluBackward, Forward: reluForward, Recompute: reluRecompute, GraphForward: graphForwardUnary((*Tape).ReLU), GraphBackward: graphReLURule},
		{Name: "abs", Backward: absBackward, Forward: absForward, Recompute: absRecompute, GraphForward: graphForwardUnary((*Tape).Abs), GraphBackward: graphAbsRule},
		{Name: "sqrt", Backward: sqrtBackward, Forward: sqrtForward, Recompute: sqrtRecompute, GraphForward: graphForwardUnary((*Tape).Sqrt), GraphBackward: graphSqrtRule},
		{Name: "sigmoid", Backward: sigmoidBackward, Forward: sigmoidForward, Recompute: sigmoidRecompute, GraphForward: graphForwardUnary((*Tape).Sigmoid), GraphBackward: graphSigmoidRule},
		{Name: "tanh", Backward: tanhBackward, Forward: tanhForward, Recompute: tanhRecompute, GraphForward: graphForwardUnary((*Tape).Tanh), GraphBackward: graphTanhRule},
		{Name: "max", Backward: maxBackward, Forward: maxForward, Recompute: maxRecompute},
		{Name: "min", Backward: minBackward, Forward: minForward, Recompute: minRecompute},
		{Name: "gt", Backward: comparisonZeroBackward, Forward: comparisonZeroForward, Recompute: gtRecompute},
		{Name: "lt", Backward: comparisonZeroBackward, Forward: comparisonZeroForward, Recompute: ltRecompute},
		{Name: "eq", Backward: comparisonZeroBackward, Forward: comparisonZeroForward, Recompute: eqRecompute},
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

// Div records element-wise division. Semantik domain mengikuti IEEE-754
// (pembagian nol menghasilkan Inf/NaN), selaras dengan compute reference.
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

// Log records element-wise natural logarithm. Semantik domain mengikuti IEEE-754
// (log(0)=-Inf, log(negatif)=NaN), selaras dengan compute reference.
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

// ReLU records element-wise rectified linear unit.
func (t *Tape) ReLU(input *Variable) (*Variable, error) {
	if t == nil {
		return nil, errs.ErrInvalidArgument
	}
	v, err := input.Value()
	if err != nil {
		return nil, err
	}
	defer v.Close()
	out, err := reluNumberTensor(v)
	if err != nil {
		return nil, err
	}
	defer out.Close()
	return t.Apply("relu", []*Variable{input}, out)
}

// Abs records element-wise absolute value.
func (t *Tape) Abs(input *Variable) (*Variable, error) {
	if t == nil {
		return nil, errs.ErrInvalidArgument
	}
	v, err := input.Value()
	if err != nil {
		return nil, err
	}
	defer v.Close()
	out, err := absNumberTensor(v)
	if err != nil {
		return nil, err
	}
	defer out.Close()
	return t.Apply("abs", []*Variable{input}, out)
}

// Sqrt records element-wise square root (IEEE-754 domain).
func (t *Tape) Sqrt(input *Variable) (*Variable, error) {
	if t == nil {
		return nil, errs.ErrInvalidArgument
	}
	v, err := input.Value()
	if err != nil {
		return nil, err
	}
	defer v.Close()
	out, err := sqrtNumberTensor(v)
	if err != nil {
		return nil, err
	}
	defer out.Close()
	return t.Apply("sqrt", []*Variable{input}, out)
}

// Sigmoid records element-wise sigmoid.
func (t *Tape) Sigmoid(input *Variable) (*Variable, error) {
	if t == nil {
		return nil, errs.ErrInvalidArgument
	}
	v, err := input.Value()
	if err != nil {
		return nil, err
	}
	defer v.Close()
	out, err := sigmoidNumberTensor(v)
	if err != nil {
		return nil, err
	}
	defer out.Close()
	return t.Apply("sigmoid", []*Variable{input}, out)
}

// Tanh records element-wise hyperbolic tangent.
func (t *Tape) Tanh(input *Variable) (*Variable, error) {
	if t == nil {
		return nil, errs.ErrInvalidArgument
	}
	v, err := input.Value()
	if err != nil {
		return nil, err
	}
	defer v.Close()
	out, err := tanhNumberTensor(v)
	if err != nil {
		return nil, err
	}
	defer out.Close()
	return t.Apply("tanh", []*Variable{input}, out)
}

// Max records element-wise maximum with broadcast support.
func (t *Tape) Max(left, right *Variable) (*Variable, error) {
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
	out, err := maxNumberTensors(lv, rv)
	if err != nil {
		return nil, err
	}
	defer out.Close()
	return t.Apply("max", []*Variable{left, right}, out)
}

// Min records element-wise minimum with broadcast support.
func (t *Tape) Min(left, right *Variable) (*Variable, error) {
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
	out, err := minNumberTensors(lv, rv)
	if err != nil {
		return nil, err
	}
	defer out.Close()
	return t.Apply("min", []*Variable{left, right}, out)
}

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
func sigmoidRecompute(_ context.Context, inputs []*tensor.Tensor) (*tensor.Tensor, error) {
	if len(inputs) != 1 {
		return nil, errs.ErrInvalidArgument
	}
	return sigmoidNumberTensor(inputs[0])
}
func tanhRecompute(_ context.Context, inputs []*tensor.Tensor) (*tensor.Tensor, error) {
	if len(inputs) != 1 {
		return nil, errs.ErrInvalidArgument
	}
	return tanhNumberTensor(inputs[0])
}
func maxRecompute(_ context.Context, inputs []*tensor.Tensor) (*tensor.Tensor, error) {
	if len(inputs) != 2 {
		return nil, errs.ErrInvalidArgument
	}
	return maxNumberTensors(inputs[0], inputs[1])
}
func minRecompute(_ context.Context, inputs []*tensor.Tensor) (*tensor.Tensor, error) {
	if len(inputs) != 2 {
		return nil, errs.ErrInvalidArgument
	}
	return minNumberTensors(inputs[0], inputs[1])
}
func gtRecompute(_ context.Context, inputs []*tensor.Tensor) (*tensor.Tensor, error) {
	if len(inputs) != 2 {
		return nil, errs.ErrInvalidArgument
	}
	return gtNumberTensors(inputs[0], inputs[1])
}
func ltRecompute(_ context.Context, inputs []*tensor.Tensor) (*tensor.Tensor, error) {
	if len(inputs) != 2 {
		return nil, errs.ErrInvalidArgument
	}
	return ltNumberTensors(inputs[0], inputs[1])
}
func eqRecompute(_ context.Context, inputs []*tensor.Tensor) (*tensor.Tensor, error) {
	if len(inputs) != 2 {
		return nil, errs.ErrInvalidArgument
	}
	return eqNumberTensors(inputs[0], inputs[1])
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
		GraphForward: func(g *Tape, inputs []*Variable) (*Variable, error) {
			if len(inputs) != 1 {
				return nil, errs.ErrInvalidArgument
			}
			return g.Reshape(inputs[0], newShape...)
		},
		GraphBackward: func(g *Tape, grad *Variable, inputs []*Variable) ([]*Variable, error) {
			if len(inputs) != 1 {
				return nil, errs.ErrInvalidArgument
			}
			inDims, _, err := variableDims(inputs[0])
			if err != nil {
				return nil, err
			}
			out, err := g.Reshape(grad, inDims...)
			if err != nil {
				return nil, err
			}
			return []*Variable{out}, nil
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
		GraphForward: func(g *Tape, inputs []*Variable) (*Variable, error) {
			if len(inputs) != 1 {
				return nil, errs.ErrInvalidArgument
			}
			return g.Transpose(inputs[0], axesCopy...)
		},
		GraphBackward: func(g *Tape, grad *Variable, inputs []*Variable) ([]*Variable, error) {
			if len(inputs) != 1 {
				return nil, errs.ErrInvalidArgument
			}
			out, err := g.Transpose(grad, inv...)
			if err != nil {
				return nil, err
			}
			return []*Variable{out}, nil
		},
	}
	return t.applyOperation(op, []*Variable{input}, out)
}

// Concat records concatenation along axis. Gradients are split back to input shapes.
func (t *Tape) Concat(inputs []*Variable, axis int) (*Variable, error) {
	if t == nil || len(inputs) == 0 {
		return nil, errs.ErrInvalidArgument
	}
	vals := make([]*tensor.Tensor, 0, len(inputs))
	for _, in := range inputs {
		v, err := in.Value()
		if err != nil {
			for _, vv := range vals {
				_ = vv.Close()
			}
			return nil, err
		}
		vals = append(vals, v)
	}
	out, err := concatNumberTensors(vals, axis)
	for _, v := range vals {
		_ = v.Close()
	}
	if err != nil {
		return nil, err
	}
	defer out.Close()
	sizes := make([]int64, len(inputs))
	for i, in := range inputs {
		v, err := in.Value()
		if err != nil {
			return nil, err
		}
		m, _ := v.Metadata()
		_ = v.Close()
		ax := axis
		if ax < 0 {
			ax = m.Shape().Rank() + ax
		}
		sizes[i] = m.Shape().Dims()[ax]
	}
	op := Operation{
		Name: "concat",
		Backward: func(_ context.Context, gradOutput *tensor.Tensor, ins []*tensor.Tensor, _ *tensor.Tensor) ([]*tensor.Tensor, error) {
			parts, err := splitNumberTensor(gradOutput, axis, sizes)
			if err != nil {
				return nil, err
			}
			return parts, nil
		},
		Forward: func(_ context.Context, _ []*tensor.Tensor, tangents []*tensor.Tensor, _ *tensor.Tensor) (*tensor.Tensor, error) {
			nonNil := make([]*tensor.Tensor, 0, len(tangents))
			owned := make([]bool, len(tangents))
			closeOwned := func() {
				for j, n := range nonNil {
					if owned[j] {
						_ = n.Close()
					}
				}
			}
			for i, tan := range tangents {
				if tan != nil {
					nonNil = append(nonNil, tan)
					continue
				}
				z, err := fillLikeFromVar(inputs[i])
				if err != nil {
					closeOwned()
					return nil, err
				}
				owned[i] = true
				nonNil = append(nonNil, z)
			}
			out, err := concatNumberTensors(nonNil, axis)
			closeOwned()
			return out, err
		},
		Recompute: func(_ context.Context, ins []*tensor.Tensor) (*tensor.Tensor, error) {
			return concatNumberTensors(ins, axis)
		},
	}
	return t.applyOperation(op, inputs, out)
}

func fillLikeFromVar(v *Variable) (*tensor.Tensor, error) {
	val, err := v.Value()
	if err != nil {
		return nil, err
	}
	defer val.Close()
	return fillLike(val, 0)
}

// Stack records stacking along axis.
func (t *Tape) Stack(inputs []*Variable, axis int) (*Variable, error) {
	if t == nil || len(inputs) == 0 {
		return nil, errs.ErrInvalidArgument
	}
	vals := make([]*tensor.Tensor, 0, len(inputs))
	for _, in := range inputs {
		v, err := in.Value()
		if err != nil {
			for _, vv := range vals {
				_ = vv.Close()
			}
			return nil, err
		}
		vals = append(vals, v)
	}
	out, err := stackNumberTensors(vals, axis)
	for _, v := range vals {
		_ = v.Close()
	}
	if err != nil {
		return nil, err
	}
	defer out.Close()
	op := Operation{
		Name: "stack",
		Backward: func(_ context.Context, gradOutput *tensor.Tensor, _ []*tensor.Tensor, _ *tensor.Tensor) ([]*tensor.Tensor, error) {
			return unstackNumberTensor(gradOutput, axis)
		},
		Forward: func(_ context.Context, _ []*tensor.Tensor, tangents []*tensor.Tensor, _ *tensor.Tensor) (*tensor.Tensor, error) {
			nonNil := make([]*tensor.Tensor, 0, len(tangents))
			owned := make([]bool, len(tangents))
			closeOwned := func() {
				for j, n := range nonNil {
					if owned[j] {
						_ = n.Close()
					}
				}
			}
			for i, tan := range tangents {
				if tan != nil {
					nonNil = append(nonNil, tan)
					continue
				}
				z, err := fillLikeFromVar(inputs[i])
				if err != nil {
					closeOwned()
					return nil, err
				}
				owned[i] = true
				nonNil = append(nonNil, z)
			}
			out, err := stackNumberTensors(nonNil, axis)
			closeOwned()
			return out, err
		},
		Recompute: func(_ context.Context, ins []*tensor.Tensor) (*tensor.Tensor, error) {
			return stackNumberTensors(ins, axis)
		},
	}
	return t.applyOperation(op, inputs, out)
}

// Split records splitting along axis into sizes.
// Split records splitting along axis into sizes.
func (t *Tape) Split(input *Variable, axis int, sizes []int64) ([]*Variable, error) {
	if t == nil || len(sizes) == 0 {
		return nil, errs.ErrInvalidArgument
	}
	v, err := input.Value()
	if err != nil {
		return nil, err
	}
	parts, err := splitNumberTensor(v, axis, sizes)
	_ = v.Close()
	if err != nil {
		return nil, err
	}
	outVars := make([]*Variable, 0, len(parts))
	for i, p := range parts {
		idx := i
		op := Operation{
			Name: "split",
			Backward: func(_ context.Context, gradOutput *tensor.Tensor, ins []*tensor.Tensor, _ *tensor.Tensor) ([]*tensor.Tensor, error) {
				full, err := fillLike(ins[0], 0)
				if err != nil {
					return nil, err
				}
				fvals, dt, fshape, err := readNumbers(full)
				_ = full.Close()
				if err != nil {
					return nil, err
				}
				gvals, _, gshape, err := readNumbers(gradOutput)
				if err != nil {
					return nil, err
				}
				ax := axis
				if ax < 0 {
					ax = len(fshape) + ax
				}
				off := int64(0)
				for k := 0; k < idx; k++ {
					off += sizes[k]
				}
				outStrides := rowMajorStrides(fshape)
				inStrides := rowMajorStrides(gshape)
				n := int64(1)
				for _, d := range gshape {
					n *= d
				}
				for k := int64(0); k < n; k++ {
					coords := coordsFromFlat(k, gshape, inStrides)
					coords[ax] += off
					oi := flatFromCoords(coords, outStrides)
					fvals[oi] = gvals[k]
				}
				res, err := numberTensor(dt, fvals, fshape...)
				if err != nil {
					return nil, err
				}
				return []*tensor.Tensor{res}, nil
			},
			Forward: func(_ context.Context, _ []*tensor.Tensor, tangents []*tensor.Tensor, _ *tensor.Tensor) (*tensor.Tensor, error) {
				if len(tangents) != 1 || tangents[0] == nil {
					return nil, errs.ErrNoGradient
				}
				parts, err := splitNumberTensor(tangents[0], axis, sizes)
				if err != nil {
					return nil, err
				}
				out := parts[idx]
				for j, pp := range parts {
					if j != idx {
						_ = pp.Close()
					}
				}
				return out, nil
			},
			Recompute: func(_ context.Context, ins []*tensor.Tensor) (*tensor.Tensor, error) {
				parts, err := splitNumberTensor(ins[0], axis, sizes)
				if err != nil {
					return nil, err
				}
				out := parts[idx]
				for j, pp := range parts {
					if j != idx {
						_ = pp.Close()
					}
				}
				return out, nil
			},
		}
		ov, err := t.applyOperation(op, []*Variable{input}, p)
		_ = p.Close()
		if err != nil {
			return nil, err
		}
		outVars = append(outVars, ov)
	}
	return outVars, nil
}

// Where records elementwise selection: cond!=0 ? x : y.
func (t *Tape) Where(cond, x, y *Variable) (*Variable, error) {
	if t == nil {
		return nil, errs.ErrInvalidArgument
	}
	cv, err := cond.Value()
	if err != nil {
		return nil, err
	}
	defer cv.Close()
	xv, err := x.Value()
	if err != nil {
		return nil, err
	}
	defer xv.Close()
	yv, err := y.Value()
	if err != nil {
		return nil, err
	}
	defer yv.Close()
	out, err := whereNumberTensors(cv, xv, yv)
	if err != nil {
		return nil, err
	}
	defer out.Close()
	op := Operation{
		Name: "where",
		Backward: func(_ context.Context, gradOutput *tensor.Tensor, ins []*tensor.Tensor, _ *tensor.Tensor) ([]*tensor.Tensor, error) {
			cv, _, _, err := readNumbers(ins[0])
			if err != nil {
				return nil, err
			}
			gv, _, _, err := readNumbers(gradOutput)
			if err != nil {
				return nil, err
			}
			xz, err := zeroLike(ins[1])
			if err != nil {
				return nil, err
			}
			yz, err := fillLike(ins[2], 0)
			if err != nil {
				_ = xz.Close()
				return nil, err
			}
			xv, xdt, xshape, err := readNumbers(xz)
			if err != nil {
				_ = xz.Close()
				_ = yz.Close()
				return nil, err
			}
			yv, ydt, yshape, err := readNumbers(yz)
			if err != nil {
				_ = xz.Close()
				_ = yz.Close()
				return nil, err
			}
			_ = xz.Close()
			_ = yz.Close()
			for i := range gv {
				if cv[i] != 0 {
					xv[i] = gv[i]
				} else {
					yv[i] = gv[i]
				}
			}
			gx, err := numberTensor(xdt, xv, xshape...)
			if err != nil {
				return nil, err
			}
			gy, err := numberTensor(ydt, yv, yshape...)
			if err != nil {
				_ = gx.Close()
				return nil, err
			}
			gc, err := fillLike(ins[0], 0)
			if err != nil {
				_ = gx.Close()
				_ = gy.Close()
				return nil, err
			}
			return []*tensor.Tensor{gc, gx, gy}, nil
		},
		Forward: func(_ context.Context, ins []*tensor.Tensor, tangents []*tensor.Tensor, output *tensor.Tensor) (*tensor.Tensor, error) {
			if len(tangents) != 3 {
				return nil, errs.ErrNoGradient
			}
			if tangents[1] == nil && tangents[2] == nil {
				return fillLike(output, 0)
			}
			tx := tangents[1]
			ty := tangents[2]
			var err error
			if tx == nil {
				tx, err = fillLike(ins[0], 0)
				if err != nil {
					return nil, err
				}
				defer tx.Close()
			}
			if ty == nil {
				ty, err = fillLike(ins[0], 0)
				if err != nil {
					return nil, err
				}
				defer ty.Close()
			}
			return whereNumberTensors(ins[0], tx, ty)
		},
		Recompute: func(_ context.Context, ins []*tensor.Tensor) (*tensor.Tensor, error) {
			return whereNumberTensors(ins[0], ins[1], ins[2])
		},
	}
	return t.applyOperation(op, []*Variable{cond, x, y}, out)
}

// Gather records gather along axis.
func (t *Tape) Gather(data, index *Variable, axis int) (*Variable, error) {
	if t == nil {
		return nil, errs.ErrInvalidArgument
	}
	dv, err := data.Value()
	if err != nil {
		return nil, err
	}
	defer dv.Close()
	iv, err := index.Value()
	if err != nil {
		return nil, err
	}
	defer iv.Close()
	out, err := gatherNumberTensor(dv, iv, axis)
	if err != nil {
		return nil, err
	}
	defer out.Close()
	op := Operation{
		Name: "gather",
		Backward: func(_ context.Context, gradOutput *tensor.Tensor, ins []*tensor.Tensor, _ *tensor.Tensor) ([]*tensor.Tensor, error) {
			idxVals, idxShape, err := readIntIndices(ins[1])
			if err != nil {
				return nil, err
			}
			gvals, dt, _, err := readNumbers(gradOutput)
			if err != nil {
				return nil, err
			}
			dvals, _, dShape, err := readNumbers(ins[0])
			if err != nil {
				return nil, err
			}
			out := make([]float64, len(dvals))
			ax := axis
			if ax < 0 {
				ax = len(dShape) + ax
			}
			dStrides := rowMajorStrides(dShape)
			iStrides := rowMajorStrides(idxShape)
			n := int64(1)
			for _, d := range idxShape {
				n *= d
			}
			for i := int64(0); i < n; i++ {
				coords := coordsFromFlat(i, idxShape, iStrides)
				idx := idxVals[i]
				if idx < 0 {
					idx += dShape[ax]
				}
				dCoords := append([]int64(nil), coords...)
				dCoords[ax] = idx
				out[flatFromCoords(dCoords, dStrides)] += gvals[i]
			}
			gd, err := numberTensor(dt, out, dShape...)
			if err != nil {
				return nil, err
			}
			gi, err := zeroLike(ins[1])
			if err != nil {
				_ = gd.Close()
				return nil, err
			}
			return []*tensor.Tensor{gd, gi}, nil
		},
		Forward: func(_ context.Context, ins []*tensor.Tensor, tangents []*tensor.Tensor, output *tensor.Tensor) (*tensor.Tensor, error) {
			if len(tangents) < 1 || tangents[0] == nil {
				if output == nil {
					return nil, errs.ErrInvalidArgument
				}
				return fillLike(output, 0)
			}
			return gatherNumberTensor(tangents[0], ins[1], axis)
		},
		Recompute: func(_ context.Context, ins []*tensor.Tensor) (*tensor.Tensor, error) {
			return gatherNumberTensor(ins[0], ins[1], axis)
		},
	}
	return t.applyOperation(op, []*Variable{data, index}, out)
}

// Scatter records scatter along axis (last write wins), output shape == data shape.
func (t *Tape) Scatter(data, index, src *Variable, axis int) (*Variable, error) {
	if t == nil {
		return nil, errs.ErrInvalidArgument
	}
	dv, err := data.Value()
	if err != nil {
		return nil, err
	}
	defer dv.Close()
	iv, err := index.Value()
	if err != nil {
		return nil, err
	}
	defer iv.Close()
	sv, err := src.Value()
	if err != nil {
		return nil, err
	}
	defer sv.Close()
	out, err := scatterNumberTensor(dv, iv, sv, axis)
	if err != nil {
		return nil, err
	}
	defer out.Close()
	op := Operation{
		Name: "scatter",
		Backward: func(_ context.Context, gradOutput *tensor.Tensor, ins []*tensor.Tensor, _ *tensor.Tensor) ([]*tensor.Tensor, error) {
			idxVals, idxShape, err := readIntIndices(ins[1])
			if err != nil {
				return nil, err
			}
			gvals, dt, dShape, err := readNumbers(gradOutput)
			if err != nil {
				return nil, err
			}
			svals, _, _, err := readNumbers(ins[2])
			if err != nil {
				return nil, err
			}
			gradData := append([]float64(nil), gvals...)
			gradSrc := make([]float64, len(svals))
			ax := axis
			if ax < 0 {
				ax = len(dShape) + ax
			}
			dStrides := rowMajorStrides(dShape)
			iStrides := rowMajorStrides(idxShape)
			n := int64(1)
			for _, d := range idxShape {
				n *= d
			}
			// last-write-wins: only the last source writing a destination receives grad.
			lastWriter := make(map[int64]int64)
			for i := int64(0); i < n; i++ {
				coords := coordsFromFlat(i, idxShape, iStrides)
				idx := idxVals[i]
				if idx < 0 {
					idx += dShape[ax]
				}
				dCoords := append([]int64(nil), coords...)
				dCoords[ax] = idx
				di := flatFromCoords(dCoords, dStrides)
				lastWriter[di] = i
			}
			for di, i := range lastWriter {
				gradSrc[i] = gvals[di]
				gradData[di] = 0
			}
			gd, err := numberTensor(dt, gradData, dShape...)
			if err != nil {
				return nil, err
			}
			gs, err := numberTensor(dt, gradSrc, idxShape...)
			if err != nil {
				_ = gd.Close()
				return nil, err
			}
			gi, err := zeroLike(ins[1])
			if err != nil {
				_ = gd.Close()
				_ = gs.Close()
				return nil, err
			}
			return []*tensor.Tensor{gd, gi, gs}, nil
		},
		Forward: func(_ context.Context, ins []*tensor.Tensor, tangents []*tensor.Tensor, output *tensor.Tensor) (*tensor.Tensor, error) {
			if len(tangents) != 3 {
				return nil, errs.ErrNoGradient
			}
			td := tangents[0]
			ts := tangents[2]
			if td == nil && ts == nil {
				if output == nil {
					return nil, errs.ErrInvalidArgument
				}
				return fillLike(output, 0)
			}
			var err error
			if td == nil {
				td, err = fillLike(ins[0], 0)
				if err != nil {
					return nil, err
				}
				defer td.Close()
			}
			if ts == nil {
				ts, err = fillLike(ins[2], 0)
				if err != nil {
					return nil, err
				}
				defer ts.Close()
			}
			return scatterNumberTensor(td, ins[1], ts, axis)
		},
		Recompute: func(_ context.Context, ins []*tensor.Tensor) (*tensor.Tensor, error) {
			return scatterNumberTensor(ins[0], ins[1], ins[2], axis)
		},
	}
	return t.applyOperation(op, []*Variable{data, index, src}, out)
}
