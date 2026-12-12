package autograd

import (
	"github.com/adhitiad/gotorch/src/dtype"
	"github.com/adhitiad/gotorch/src/errs"
)

// graphForwardUnary membungkus operasi tape unary sebagai GraphForwardFunc.
func graphForwardUnary(fn func(*Tape, *Variable) (*Variable, error)) GraphForwardFunc {
	return func(g *Tape, inputs []*Variable) (*Variable, error) {
		if len(inputs) != 1 {
			return nil, errs.ErrInvalidArgument
		}
		return fn(g, inputs[0])
	}
}

// graphForwardBinary membungkus operasi tape binary sebagai GraphForwardFunc.
func graphForwardBinary(fn func(*Tape, *Variable, *Variable) (*Variable, error)) GraphForwardFunc {
	return func(g *Tape, inputs []*Variable) (*Variable, error) {
		if len(inputs) != 2 {
			return nil, errs.ErrInvalidArgument
		}
		return fn(g, inputs[0], inputs[1])
	}
}

// variableDims mengembalikan shape dan dtype dari nilai Variable.
func variableDims(v *Variable) ([]int64, dtype.DType, error) {
	value, err := v.Value()
	if err != nil {
		return nil, dtype.Invalid, err
	}
	defer value.Close()
	meta, err := value.Metadata()
	if err != nil {
		return nil, dtype.Invalid, err
	}
	return meta.Shape().Dims(), meta.DType(), nil
}

// graphConstant membuat leaf non-diferensiabel pada gradient tape.
func graphConstant(g *Tape, dt dtype.DType, values []float64, dims ...int64) (*Variable, error) {
	tn, err := numberTensor(dt, values, dims...)
	if err != nil {
		return nil, err
	}
	defer tn.Close()
	return g.NewVariable(tn, false)
}

// graphBroadcastLike menyiarkan value ke shape reference dengan menambahkan nol.
func graphBroadcastLike(g *Tape, value, reference *Variable) (*Variable, error) {
	refDims, dt, err := variableDims(reference)
	if err != nil {
		return nil, err
	}
	valueDims, _, err := variableDims(value)
	if err != nil {
		return nil, err
	}
	if sameDims(valueDims, refDims) {
		return value, nil
	}
	refNumel, err := checkedNumel(refDims)
	if err != nil {
		return nil, err
	}
	zeros := make([]float64, refNumel)
	zeroVar, err := graphConstant(g, dt, zeros, refDims...)
	if err != nil {
		return nil, err
	}
	return g.Add(value, zeroVar)
}

// graphReduceGradientTo mereduksi grad ke shape target dengan menjumlahkan
// dimensi broadcast, diekspresikan sebagai operasi tape.
func graphReduceGradientTo(g *Tape, grad, target *Variable) (*Variable, error) {
	tDims, _, err := variableDims(target)
	if err != nil {
		return nil, err
	}
	gDims, dt, err := variableDims(grad)
	if err != nil {
		return nil, err
	}
	if _, err := broadcastShape(gDims, tDims); err != nil {
		return nil, err
	}
	if sameDims(gDims, tDims) {
		return grad, nil
	}
	axes := make([]int, 0, len(gDims))
	for i := range gDims {
		outDim := i + (len(tDims) - len(gDims))
		tDim := int64(1)
		if outDim >= 0 && outDim < len(tDims) {
			tDim = tDims[outDim]
		}
		if tDim == 1 && gDims[i] != 1 {
			axes = append(axes, i)
		}
	}
	reduced := grad
	if len(axes) > 0 {
		reduced, err = g.SumAxes(reduced, axes, true)
		if err != nil {
			return nil, err
		}
	}
	if len(tDims) != len(gDims) {
		reduced, err = g.Reshape(reduced, tDims...)
		if err != nil {
			return nil, err
		}
	}
	_ = dt
	return reduced, nil
}

// graphMask membuat mask konstanta dari nilai input memakai fn.
func graphMask(g *Tape, input *Variable, fn func(float64) float64) (*Variable, error) {
	value, err := input.Value()
	if err != nil {
		return nil, err
	}
	defer value.Close()
	numbers, dt, dims, err := readNumbers(value)
	if err != nil {
		return nil, err
	}
	mask := make([]float64, len(numbers))
	for i, v := range numbers {
		mask[i] = fn(v)
	}
	return graphConstant(g, dt, mask, dims...)
}

func graphAddRule(g *Tape, grad *Variable, inputs []*Variable) ([]*Variable, error) {
	if len(inputs) != 2 {
		return nil, errs.ErrInvalidArgument
	}
	gx, err := graphReduceGradientTo(g, grad, inputs[0])
	if err != nil {
		return nil, err
	}
	gy, err := graphReduceGradientTo(g, grad, inputs[1])
	if err != nil {
		return nil, err
	}
	return []*Variable{gx, gy}, nil
}

func graphSubRule(g *Tape, grad *Variable, inputs []*Variable) ([]*Variable, error) {
	if len(inputs) != 2 {
		return nil, errs.ErrInvalidArgument
	}
	gx, err := graphReduceGradientTo(g, grad, inputs[0])
	if err != nil {
		return nil, err
	}
	negated, err := g.Neg(grad)
	if err != nil {
		return nil, err
	}
	gy, err := graphReduceGradientTo(g, negated, inputs[1])
	if err != nil {
		return nil, err
	}
	return []*Variable{gx, gy}, nil
}

func graphMulRule(g *Tape, grad *Variable, inputs []*Variable) ([]*Variable, error) {
	if len(inputs) != 2 {
		return nil, errs.ErrInvalidArgument
	}
	left, err := g.Mul(grad, inputs[1])
	if err != nil {
		return nil, err
	}
	gx, err := graphReduceGradientTo(g, left, inputs[0])
	if err != nil {
		return nil, err
	}
	right, err := g.Mul(grad, inputs[0])
	if err != nil {
		return nil, err
	}
	gy, err := graphReduceGradientTo(g, right, inputs[1])
	if err != nil {
		return nil, err
	}
	return []*Variable{gx, gy}, nil
}

func graphDivRule(g *Tape, grad *Variable, inputs []*Variable) ([]*Variable, error) {
	if len(inputs) != 2 {
		return nil, errs.ErrInvalidArgument
	}
	quotient, err := g.Div(grad, inputs[1])
	if err != nil {
		return nil, err
	}
	gx, err := graphReduceGradientTo(g, quotient, inputs[0])
	if err != nil {
		return nil, err
	}
	// -((x/y)*grad)/y: hindari g.Mul(y,y) sebagai intermediate graph —
	// kuadrat dalam dtype input overflow/underflow semu (lihat
	// divBackward di rules.go).
	ratio, err := g.Div(inputs[0], inputs[1])
	if err != nil {
		return nil, err
	}
	numerator, err := g.Mul(ratio, grad)
	if err != nil {
		return nil, err
	}
	fraction, err := g.Div(numerator, inputs[1])
	if err != nil {
		return nil, err
	}
	negated, err := g.Neg(fraction)
	if err != nil {
		return nil, err
	}
	gy, err := graphReduceGradientTo(g, negated, inputs[1])
	if err != nil {
		return nil, err
	}
	return []*Variable{gx, gy}, nil
}

func graphNegRule(g *Tape, grad *Variable, inputs []*Variable) ([]*Variable, error) {
	if len(inputs) != 1 {
		return nil, errs.ErrInvalidArgument
	}
	out, err := g.Neg(grad)
	if err != nil {
		return nil, err
	}
	return []*Variable{out}, nil
}

func graphExpRule(g *Tape, grad *Variable, inputs []*Variable) ([]*Variable, error) {
	if len(inputs) != 1 {
		return nil, errs.ErrInvalidArgument
	}
	value, err := g.Exp(inputs[0])
	if err != nil {
		return nil, err
	}
	out, err := g.Mul(grad, value)
	if err != nil {
		return nil, err
	}
	return []*Variable{out}, nil
}

func graphLogRule(g *Tape, grad *Variable, inputs []*Variable) ([]*Variable, error) {
	if len(inputs) != 1 {
		return nil, errs.ErrInvalidArgument
	}
	out, err := g.Div(grad, inputs[0])
	if err != nil {
		return nil, err
	}
	return []*Variable{out}, nil
}

func graphSumRule(g *Tape, grad *Variable, inputs []*Variable) ([]*Variable, error) {
	if len(inputs) != 1 {
		return nil, errs.ErrInvalidArgument
	}
	out, err := graphBroadcastLike(g, grad, inputs[0])
	if err != nil {
		return nil, err
	}
	return []*Variable{out}, nil
}

func graphMeanRule(g *Tape, grad *Variable, inputs []*Variable) ([]*Variable, error) {
	if len(inputs) != 1 {
		return nil, errs.ErrInvalidArgument
	}
	dims, dt, err := variableDims(inputs[0])
	if err != nil {
		return nil, err
	}
	total, err := checkedNumel(dims)
	if err != nil {
		return nil, err
	}
	if total == 0 {
		return nil, errs.ErrInvalidArgument
	}
	scale, err := graphConstant(g, dt, []float64{1 / float64(total)})
	if err != nil {
		return nil, err
	}
	scaled, err := g.Mul(grad, scale)
	if err != nil {
		return nil, err
	}
	out, err := graphBroadcastLike(g, scaled, inputs[0])
	if err != nil {
		return nil, err
	}
	return []*Variable{out}, nil
}
