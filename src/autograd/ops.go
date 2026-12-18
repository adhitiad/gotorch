package autograd

import (
	"context"

	"github.com/adhitiad/gotorch/src/errs"
	"github.com/adhitiad/gotorch/src/tensor"
)

// builtinOperationList adalah daftar operasi bawaan yang immutable. Operation
// hanya berisi pointer fungsi sehingga aman dibagikan; slice tidak pernah
// dimutasi oleh Tape mana pun (NewTape menyalin entri ke map miliknya).
var builtinOperationList = []Operation{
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

func builtinOperations() []Operation { return builtinOperationList }

// Add records element-wise addition with broadcast-compatible shapes and
// equal float32/float64 dtypes.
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

// Mul records element-wise multiplication for broadcast-compatible float32/float64 tensors.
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

// Sub records element-wise subtraction with broadcast-compatible shapes and
// equal float32/float64 dtypes.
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
