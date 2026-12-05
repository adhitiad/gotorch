package autograd

import (
	"context"
	"fmt"
	"math"

	"github.com/adhitiad/gotorch/src/errs"
	"github.com/adhitiad/gotorch/src/tensor"
)

func addBackward(_ context.Context, gradOutput *tensor.Tensor, inputs []*tensor.Tensor, _ *tensor.Tensor) ([]*tensor.Tensor, error) {
	if len(inputs) != 2 {
		return nil, errs.ErrInvalidArgument
	}
	left, err := reduceGradientTo(gradOutput, inputs[0])
	if err != nil {
		return nil, err
	}
	right, err := reduceGradientTo(gradOutput, inputs[1])
	if err != nil {
		_ = left.Close()
		return nil, err
	}
	return []*tensor.Tensor{left, right}, nil
}

func addForward(_ context.Context, _ []*tensor.Tensor, tangents []*tensor.Tensor, _ *tensor.Tensor) (*tensor.Tensor, error) {
	if len(tangents) != 2 {
		return nil, errs.ErrInvalidArgument
	}
	switch {
	case tangents[0] == nil && tangents[1] == nil:
		return nil, errs.ErrNoGradient
	case tangents[0] == nil:
		return tangents[1].Copy()
	case tangents[1] == nil:
		return tangents[0].Copy()
	default:
		return addNumberTensors(tangents[0], tangents[1])
	}
}

func mulBackward(_ context.Context, gradOutput *tensor.Tensor, inputs []*tensor.Tensor, _ *tensor.Tensor) ([]*tensor.Tensor, error) {
	if len(inputs) != 2 {
		return nil, errs.ErrInvalidArgument
	}
	leftFull, err := multiplyNumberTensors(gradOutput, inputs[1])
	if err != nil {
		return nil, err
	}
	rightFull, err := multiplyNumberTensors(gradOutput, inputs[0])
	if err != nil {
		_ = leftFull.Close()
		return nil, err
	}
	left, err := reduceGradientTo(leftFull, inputs[0])
	_ = leftFull.Close()
	if err != nil {
		_ = rightFull.Close()
		return nil, err
	}
	right, err := reduceGradientTo(rightFull, inputs[1])
	_ = rightFull.Close()
	if err != nil {
		_ = left.Close()
		return nil, err
	}
	return []*tensor.Tensor{left, right}, nil
}

func mulForward(_ context.Context, inputs []*tensor.Tensor, tangents []*tensor.Tensor, _ *tensor.Tensor) (*tensor.Tensor, error) {
	if len(inputs) != 2 || len(tangents) != 2 {
		return nil, errs.ErrInvalidArgument
	}
	var result *tensor.Tensor
	if tangents[0] != nil {
		var err error
		result, err = multiplyNumberTensors(tangents[0], inputs[1])
		if err != nil {
			return nil, err
		}
	}
	if tangents[1] != nil {
		term, err := multiplyNumberTensors(inputs[0], tangents[1])
		if err != nil {
			if result != nil {
				_ = result.Close()
			}
			return nil, err
		}
		if result == nil {
			return term, nil
		}
		combined, addErr := addNumberTensors(result, term)
		_ = result.Close()
		_ = term.Close()
		if addErr != nil {
			return nil, addErr
		}
		result = combined
	}
	if result == nil {
		return nil, errs.ErrNoGradient
	}
	return result, nil
}

func sumBackward(_ context.Context, gradOutput *tensor.Tensor, inputs []*tensor.Tensor, _ *tensor.Tensor) ([]*tensor.Tensor, error) {
	if len(inputs) != 1 {
		return nil, errs.ErrInvalidArgument
	}
	seed, _, _, err := readNumbers(gradOutput)
	if err != nil {
		return nil, err
	}
	if len(seed) != 1 {
		return nil, errs.ErrGradientShapeMismatch
	}
	gradient, err := fillLike(inputs[0], seed[0])
	if err != nil {
		return nil, err
	}
	return []*tensor.Tensor{gradient}, nil
}

func sumForward(_ context.Context, _ []*tensor.Tensor, tangents []*tensor.Tensor, _ *tensor.Tensor) (*tensor.Tensor, error) {
	if len(tangents) != 1 || tangents[0] == nil {
		return nil, errs.ErrNoGradient
	}
	return sumNumberTensor(tangents[0])
}

func subBackward(_ context.Context, gradOutput *tensor.Tensor, inputs []*tensor.Tensor, _ *tensor.Tensor) ([]*tensor.Tensor, error) {
	if len(inputs) != 2 {
		return nil, errs.ErrInvalidArgument
	}
	leftFull, err := gradOutput.Copy()
	if err != nil {
		return nil, err
	}
	rightFull, err := negateNumberTensor(gradOutput)
	if err != nil {
		_ = leftFull.Close()
		return nil, err
	}
	left, err := reduceGradientTo(leftFull, inputs[0])
	_ = leftFull.Close()
	if err != nil {
		_ = rightFull.Close()
		return nil, err
	}
	right, err := reduceGradientTo(rightFull, inputs[1])
	_ = rightFull.Close()
	if err != nil {
		_ = left.Close()
		return nil, err
	}
	return []*tensor.Tensor{left, right}, nil
}

func subForward(_ context.Context, _ []*tensor.Tensor, tangents []*tensor.Tensor, _ *tensor.Tensor) (*tensor.Tensor, error) {
	if len(tangents) != 2 {
		return nil, errs.ErrInvalidArgument
	}
	switch {
	case tangents[0] == nil && tangents[1] == nil:
		return nil, errs.ErrNoGradient
	case tangents[0] == nil:
		return negateNumberTensor(tangents[1])
	case tangents[1] == nil:
		return tangents[0].Copy()
	default:
		return subtractNumberTensors(tangents[0], tangents[1])
	}
}

func divBackward(_ context.Context, gradOutput *tensor.Tensor, inputs []*tensor.Tensor, _ *tensor.Tensor) ([]*tensor.Tensor, error) {
	if len(inputs) != 2 {
		return nil, errs.ErrInvalidArgument
	}
	// d/dx x/y = 1/y
	leftFull, err := divideNumberTensors(gradOutput, inputs[1])
	if err != nil {
		return nil, err
	}
	// d/dy x/y = -x/y^2
	y2, err := multiplyNumberTensors(inputs[1], inputs[1])
	if err != nil {
		_ = leftFull.Close()
		return nil, err
	}
	xOverY2, err := divideNumberTensors(inputs[0], y2)
	_ = y2.Close()
	if err != nil {
		_ = leftFull.Close()
		return nil, err
	}
	negXOverY2, err := negateNumberTensor(xOverY2)
	_ = xOverY2.Close()
	if err != nil {
		_ = leftFull.Close()
		return nil, err
	}
	rightFull, err := multiplyNumberTensors(gradOutput, negXOverY2)
	_ = negXOverY2.Close()
	if err != nil {
		_ = leftFull.Close()
		return nil, err
	}
	left, err := reduceGradientTo(leftFull, inputs[0])
	_ = leftFull.Close()
	if err != nil {
		_ = rightFull.Close()
		return nil, err
	}
	right, err := reduceGradientTo(rightFull, inputs[1])
	_ = rightFull.Close()
	if err != nil {
		_ = left.Close()
		return nil, err
	}
	return []*tensor.Tensor{left, right}, nil
}

func divForward(_ context.Context, inputs []*tensor.Tensor, tangents []*tensor.Tensor, _ *tensor.Tensor) (*tensor.Tensor, error) {
	if len(inputs) != 2 || len(tangents) != 2 {
		return nil, errs.ErrInvalidArgument
	}
	var result *tensor.Tensor
	if tangents[0] != nil {
		var err error
		result, err = divideNumberTensors(tangents[0], inputs[1])
		if err != nil {
			return nil, err
		}
	}
	if tangents[1] != nil {
		y2, err := multiplyNumberTensors(inputs[1], inputs[1])
		if err != nil {
			if result != nil {
				_ = result.Close()
			}
			return nil, err
		}
		xOverY2, err := divideNumberTensors(inputs[0], y2)
		_ = y2.Close()
		if err != nil {
			if result != nil {
				_ = result.Close()
			}
			return nil, err
		}
		neg, err := negateNumberTensor(xOverY2)
		_ = xOverY2.Close()
		if err != nil {
			if result != nil {
				_ = result.Close()
			}
			return nil, err
		}
		term, err := multiplyNumberTensors(tangents[1], neg)
		_ = neg.Close()
		if err != nil {
			if result != nil {
				_ = result.Close()
			}
			return nil, err
		}
		if result == nil {
			return term, nil
		}
		combined, addErr := addNumberTensors(result, term)
		_ = result.Close()
		_ = term.Close()
		if addErr != nil {
			return nil, addErr
		}
		result = combined
	}
	if result == nil {
		return nil, errs.ErrNoGradient
	}
	return result, nil
}

func negBackward(_ context.Context, gradOutput *tensor.Tensor, inputs []*tensor.Tensor, _ *tensor.Tensor) ([]*tensor.Tensor, error) {
	if len(inputs) != 1 {
		return nil, errs.ErrInvalidArgument
	}
	g, err := negateNumberTensor(gradOutput)
	if err != nil {
		return nil, err
	}
	return []*tensor.Tensor{g}, nil
}

func negForward(_ context.Context, _ []*tensor.Tensor, tangents []*tensor.Tensor, _ *tensor.Tensor) (*tensor.Tensor, error) {
	if len(tangents) != 1 || tangents[0] == nil {
		return nil, errs.ErrNoGradient
	}
	return negateNumberTensor(tangents[0])
}

func expBackward(_ context.Context, gradOutput *tensor.Tensor, _ []*tensor.Tensor, output *tensor.Tensor) ([]*tensor.Tensor, error) {
	g, err := multiplyNumberTensors(gradOutput, output)
	if err != nil {
		return nil, err
	}
	return []*tensor.Tensor{g}, nil
}

func expForward(_ context.Context, _ []*tensor.Tensor, tangents []*tensor.Tensor, output *tensor.Tensor) (*tensor.Tensor, error) {
	if len(tangents) != 1 || tangents[0] == nil {
		return nil, errs.ErrNoGradient
	}
	return multiplyNumberTensors(tangents[0], output)
}

func logBackward(_ context.Context, gradOutput *tensor.Tensor, inputs []*tensor.Tensor, _ *tensor.Tensor) ([]*tensor.Tensor, error) {
	if len(inputs) != 1 {
		return nil, errs.ErrInvalidArgument
	}
	g, err := divideNumberTensors(gradOutput, inputs[0])
	if err != nil {
		return nil, err
	}
	return []*tensor.Tensor{g}, nil
}

func logForward(_ context.Context, inputs []*tensor.Tensor, tangents []*tensor.Tensor, _ *tensor.Tensor) (*tensor.Tensor, error) {
	if len(inputs) != 1 || len(tangents) != 1 || tangents[0] == nil {
		return nil, errs.ErrNoGradient
	}
	return divideNumberTensors(tangents[0], inputs[0])
}

func reluBackward(_ context.Context, gradOutput *tensor.Tensor, inputs []*tensor.Tensor, _ *tensor.Tensor) ([]*tensor.Tensor, error) {
	if len(inputs) != 1 {
		return nil, errs.ErrInvalidArgument
	}
	x, _, _, err := readNumbers(inputs[0])
	if err != nil {
		return nil, err
	}
	g, dt, shape, err := readNumbers(gradOutput)
	if err != nil {
		return nil, err
	}
	out := make([]float64, len(g))
	for i := range g {
		if x[i] > 0 {
			out[i] = g[i]
		}
	}
	t, err := numberTensor(dt, out, shape...)
	if err != nil {
		return nil, err
	}
	return []*tensor.Tensor{t}, nil
}

func reluForward(_ context.Context, _ []*tensor.Tensor, tangents []*tensor.Tensor, output *tensor.Tensor) (*tensor.Tensor, error) {
	if len(tangents) != 1 || tangents[0] == nil {
		return nil, errs.ErrNoGradient
	}
	out, _, _, err := readNumbers(output)
	if err != nil {
		return nil, err
	}
	tan, dt, shape, err := readNumbers(tangents[0])
	if err != nil {
		return nil, err
	}
	res := make([]float64, len(tan))
	for i := range tan {
		if out[i] > 0 {
			res[i] = tan[i]
		}
	}
	return numberTensor(dt, res, shape...)
}

func absBackward(_ context.Context, gradOutput *tensor.Tensor, inputs []*tensor.Tensor, _ *tensor.Tensor) ([]*tensor.Tensor, error) {
	if len(inputs) != 1 {
		return nil, errs.ErrInvalidArgument
	}
	x, _, _, err := readNumbers(inputs[0])
	if err != nil {
		return nil, err
	}
	g, dt, shape, err := readNumbers(gradOutput)
	if err != nil {
		return nil, err
	}
	out := make([]float64, len(g))
	for i := range g {
		if x[i] > 0 {
			out[i] = g[i]
		} else if x[i] < 0 {
			out[i] = -g[i]
		}
	}
	t, err := numberTensor(dt, out, shape...)
	if err != nil {
		return nil, err
	}
	return []*tensor.Tensor{t}, nil
}

func absForward(_ context.Context, inputs []*tensor.Tensor, tangents []*tensor.Tensor, _ *tensor.Tensor) (*tensor.Tensor, error) {
	if len(inputs) != 1 || len(tangents) != 1 || tangents[0] == nil {
		return nil, errs.ErrNoGradient
	}
	x, _, _, err := readNumbers(inputs[0])
	if err != nil {
		return nil, err
	}
	tan, dt, shape, err := readNumbers(tangents[0])
	if err != nil {
		return nil, err
	}
	out := make([]float64, len(tan))
	for i := range tan {
		if x[i] > 0 {
			out[i] = tan[i]
		} else if x[i] < 0 {
			out[i] = -tan[i]
		}
	}
	return numberTensor(dt, out, shape...)
}

func sqrtBackward(_ context.Context, gradOutput *tensor.Tensor, _ []*tensor.Tensor, output *tensor.Tensor) ([]*tensor.Tensor, error) {
	g, dt, shape, err := readNumbers(gradOutput)
	if err != nil {
		return nil, err
	}
	y, _, _, err := readNumbers(output)
	if err != nil {
		return nil, err
	}
	out := make([]float64, len(g))
	for i := range g {
		if y[i] != 0 {
			out[i] = g[i] / (2 * y[i])
		} else {
			out[i] = math.Inf(1) * g[i]
		}
	}
	t, err := numberTensor(dt, out, shape...)
	if err != nil {
		return nil, err
	}
	return []*tensor.Tensor{t}, nil
}

func sqrtForward(_ context.Context, _ []*tensor.Tensor, tangents []*tensor.Tensor, output *tensor.Tensor) (*tensor.Tensor, error) {
	if len(tangents) != 1 || tangents[0] == nil {
		return nil, errs.ErrNoGradient
	}
	tan, dt, shape, err := readNumbers(tangents[0])
	if err != nil {
		return nil, err
	}
	y, _, _, err := readNumbers(output)
	if err != nil {
		return nil, err
	}
	out := make([]float64, len(tan))
	for i := range tan {
		if y[i] != 0 {
			out[i] = tan[i] / (2 * y[i])
		} else {
			out[i] = math.Inf(1) * tan[i]
		}
	}
	return numberTensor(dt, out, shape...)
}

func sigmoidBackward(_ context.Context, gradOutput *tensor.Tensor, _ []*tensor.Tensor, output *tensor.Tensor) ([]*tensor.Tensor, error) {
	g, dt, shape, err := readNumbers(gradOutput)
	if err != nil {
		return nil, err
	}
	y, _, _, err := readNumbers(output)
	if err != nil {
		return nil, err
	}
	out := make([]float64, len(g))
	for i := range g {
		out[i] = g[i] * y[i] * (1 - y[i])
	}
	t, err := numberTensor(dt, out, shape...)
	if err != nil {
		return nil, err
	}
	return []*tensor.Tensor{t}, nil
}

func sigmoidForward(_ context.Context, _ []*tensor.Tensor, tangents []*tensor.Tensor, output *tensor.Tensor) (*tensor.Tensor, error) {
	if len(tangents) != 1 || tangents[0] == nil {
		return nil, errs.ErrNoGradient
	}
	tan, dt, shape, err := readNumbers(tangents[0])
	if err != nil {
		return nil, err
	}
	y, _, _, err := readNumbers(output)
	if err != nil {
		return nil, err
	}
	out := make([]float64, len(tan))
	for i := range tan {
		out[i] = tan[i] * y[i] * (1 - y[i])
	}
	return numberTensor(dt, out, shape...)
}

func tanhBackward(_ context.Context, gradOutput *tensor.Tensor, _ []*tensor.Tensor, output *tensor.Tensor) ([]*tensor.Tensor, error) {
	g, dt, shape, err := readNumbers(gradOutput)
	if err != nil {
		return nil, err
	}
	y, _, _, err := readNumbers(output)
	if err != nil {
		return nil, err
	}
	out := make([]float64, len(g))
	for i := range g {
		out[i] = g[i] * (1 - y[i]*y[i])
	}
	t, err := numberTensor(dt, out, shape...)
	if err != nil {
		return nil, err
	}
	return []*tensor.Tensor{t}, nil
}

func tanhForward(_ context.Context, _ []*tensor.Tensor, tangents []*tensor.Tensor, output *tensor.Tensor) (*tensor.Tensor, error) {
	if len(tangents) != 1 || tangents[0] == nil {
		return nil, errs.ErrNoGradient
	}
	tan, dt, shape, err := readNumbers(tangents[0])
	if err != nil {
		return nil, err
	}
	y, _, _, err := readNumbers(output)
	if err != nil {
		return nil, err
	}
	out := make([]float64, len(tan))
	for i := range tan {
		out[i] = tan[i] * (1 - y[i]*y[i])
	}
	return numberTensor(dt, out, shape...)
}

func maxBackward(_ context.Context, gradOutput *tensor.Tensor, inputs []*tensor.Tensor, _ *tensor.Tensor) ([]*tensor.Tensor, error) {
	return minMaxBackward(gradOutput, inputs, true)
}

func maxForward(_ context.Context, inputs []*tensor.Tensor, tangents []*tensor.Tensor, _ *tensor.Tensor) (*tensor.Tensor, error) {
	return minMaxForward(inputs, tangents, true)
}

func minBackward(_ context.Context, gradOutput *tensor.Tensor, inputs []*tensor.Tensor, _ *tensor.Tensor) ([]*tensor.Tensor, error) {
	return minMaxBackward(gradOutput, inputs, false)
}

func minForward(_ context.Context, inputs []*tensor.Tensor, tangents []*tensor.Tensor, _ *tensor.Tensor) (*tensor.Tensor, error) {
	return minMaxForward(inputs, tangents, false)
}

func minMaxBackward(gradOutput *tensor.Tensor, inputs []*tensor.Tensor, isMax bool) ([]*tensor.Tensor, error) {
	if len(inputs) != 2 {
		return nil, errs.ErrInvalidArgument
	}
	a, aDT, aShape, err := readNumbers(inputs[0])
	if err != nil {
		return nil, err
	}
	b, bDT, bShape, err := readNumbers(inputs[1])
	if err != nil {
		return nil, err
	}
	g, _, _, err := readNumbers(gradOutput)
	if err != nil {
		return nil, err
	}
	outShape, err := broadcastShape(aShape, bShape)
	if err != nil {
		return nil, err
	}
	outNumel := int64(1)
	for _, d := range outShape {
		outNumel *= d
	}
	ga := make([]float64, len(a))
	gb := make([]float64, len(b))
	aStrides := rowMajorStrides(aShape)
	bStrides := rowMajorStrides(bShape)
	outStrides := rowMajorStrides(outShape)
	for i := int64(0); i < outNumel; i++ {
		coords := coordsFromFlat(i, outShape, outStrides)
		ai, _ := inputIndexForCoords(coords, aShape, aStrides)
		bi, _ := inputIndexForCoords(coords, bShape, bStrides)
		av, bv, gv := a[ai], b[bi], g[i]
		selA, selB := av > bv, bv > av
		if !isMax {
			selA, selB = av < bv, bv < av
		}
		if selA {
			ga[ai] += gv
		} else if selB {
			gb[bi] += gv
		} else {
			ga[ai] += gv * 0.5
			gb[bi] += gv * 0.5
		}
	}
	gaT, err := numberTensor(aDT, ga, aShape...)
	if err != nil {
		return nil, err
	}
	gbT, err := numberTensor(bDT, gb, bShape...)
	if err != nil {
		return nil, err
	}
	return []*tensor.Tensor{gaT, gbT}, nil
}

func minMaxForward(inputs []*tensor.Tensor, tangents []*tensor.Tensor, isMax bool) (*tensor.Tensor, error) {
	if len(inputs) != 2 || len(tangents) != 2 {
		return nil, errs.ErrNoGradient
	}
	a, _, aShape, err := readNumbers(inputs[0])
	if err != nil {
		return nil, err
	}
	b, dt, bShape, err := readNumbers(inputs[1])
	if err != nil {
		return nil, err
	}
	outShape, err := broadcastShape(aShape, bShape)
	if err != nil {
		return nil, err
	}
	outNumel := int64(1)
	for _, d := range outShape {
		outNumel *= d
	}
	aStrides := rowMajorStrides(aShape)
	bStrides := rowMajorStrides(bShape)
	outStrides := rowMajorStrides(outShape)
	at, bt := tangents[0], tangents[1]
	var atv, btv []float64
	if at != nil {
		atv, _, _, err = readNumbers(at)
		if err != nil {
			return nil, err
		}
	}
	if bt != nil {
		btv, _, _, err = readNumbers(bt)
		if err != nil {
			return nil, err
		}
	}
	out := make([]float64, outNumel)
	for i := int64(0); i < outNumel; i++ {
		coords := coordsFromFlat(i, outShape, outStrides)
		ai, _ := inputIndexForCoords(coords, aShape, aStrides)
		bi, _ := inputIndexForCoords(coords, bShape, bStrides)
		av, bv := a[ai], b[bi]
		selA, selB := av > bv, bv > av
		if !isMax {
			selA, selB = av < bv, bv < av
		}
		var ta, tb float64
		if atv != nil {
			ta = atv[ai]
		}
		if btv != nil {
			tb = btv[bi]
		}
		if selA {
			out[i] = ta
		} else if selB {
			out[i] = tb
		} else {
			out[i] = 0.5 * (ta + tb)
		}
	}
	return numberTensor(dt, out, outShape...)
}

func comparisonZeroBackward(_ context.Context, gradOutput *tensor.Tensor, inputs []*tensor.Tensor, _ *tensor.Tensor) ([]*tensor.Tensor, error) {
	if len(inputs) != 2 {
		return nil, errs.ErrInvalidArgument
	}
	za, err := fillLike(inputs[0], 0)
	if err != nil {
		return nil, err
	}
	zb, err := fillLike(inputs[1], 0)
	if err != nil {
		_ = za.Close()
		return nil, err
	}
	_ = gradOutput
	return []*tensor.Tensor{za, zb}, nil
}

func comparisonZeroForward(_ context.Context, _ []*tensor.Tensor, _ []*tensor.Tensor, output *tensor.Tensor) (*tensor.Tensor, error) {
	return fillLike(output, 0)
}

func meanBackward(_ context.Context, gradOutput *tensor.Tensor, inputs []*tensor.Tensor, _ *tensor.Tensor) ([]*tensor.Tensor, error) {
	if len(inputs) != 1 {
		return nil, errs.ErrInvalidArgument
	}
	meta, err := inputs[0].Metadata()
	if err != nil {
		return nil, err
	}
	n, err := meta.Numel()
	if err != nil {
		return nil, err
	}
	if n == 0 {
		return nil, fmt.Errorf("%w: mean backward of empty tensor", errs.ErrInvalidArgument)
	}
	seed, _, _, err := readNumbers(gradOutput)
	if err != nil {
		return nil, err
	}
	if len(seed) != 1 {
		return nil, errs.ErrGradientShapeMismatch
	}
	g, err := fillLike(inputs[0], seed[0]/float64(n))
	if err != nil {
		return nil, err
	}
	return []*tensor.Tensor{g}, nil
}

func meanForward(_ context.Context, _ []*tensor.Tensor, tangents []*tensor.Tensor, _ *tensor.Tensor) (*tensor.Tensor, error) {
	if len(tangents) != 1 || tangents[0] == nil {
		return nil, errs.ErrNoGradient
	}
	return meanNumberTensor(tangents[0])
}

func matmulBackward(_ context.Context, gradOutput *tensor.Tensor, inputs []*tensor.Tensor, _ *tensor.Tensor) ([]*tensor.Tensor, error) {
	if len(inputs) != 2 {
		return nil, errs.ErrInvalidArgument
	}
	bT, err := transpose2DNumberTensor(inputs[1])
	if err != nil {
		return nil, err
	}
	gradA, err := matmulNumberTensors(gradOutput, bT)
	_ = bT.Close()
	if err != nil {
		return nil, err
	}
	aT, err := transpose2DNumberTensor(inputs[0])
	if err != nil {
		_ = gradA.Close()
		return nil, err
	}
	gradB, err := matmulNumberTensors(aT, gradOutput)
	_ = aT.Close()
	if err != nil {
		_ = gradA.Close()
		return nil, err
	}
	return []*tensor.Tensor{gradA, gradB}, nil
}

func matmulForward(_ context.Context, inputs []*tensor.Tensor, tangents []*tensor.Tensor, _ *tensor.Tensor) (*tensor.Tensor, error) {
	if len(inputs) != 2 || len(tangents) != 2 {
		return nil, errs.ErrInvalidArgument
	}
	var result *tensor.Tensor
	if tangents[0] != nil {
		var err error
		result, err = matmulNumberTensors(tangents[0], inputs[1])
		if err != nil {
			return nil, err
		}
	}
	if tangents[1] != nil {
		term, err := matmulNumberTensors(inputs[0], tangents[1])
		if err != nil {
			if result != nil {
				_ = result.Close()
			}
			return nil, err
		}
		if result == nil {
			return term, nil
		}
		combined, addErr := addNumberTensors(result, term)
		_ = result.Close()
		_ = term.Close()
		if addErr != nil {
			return nil, addErr
		}
		result = combined
	}
	if result == nil {
		return nil, errs.ErrNoGradient
	}
	return result, nil
}
