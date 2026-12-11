package autograd

import (
	"context"
	"math"

	"github.com/adhitiad/gotorch/src/errs"
	"github.com/adhitiad/gotorch/src/tensor"
)

func reluForward(_ context.Context, _ []*tensor.Tensor, tangents []*tensor.Tensor, output *tensor.Tensor) (*tensor.Tensor, error) {
	if len(tangents) != 1 || tangents[0] == nil {
		return nil, errs.ErrNoGradient
	}
	out, _, outShape, err := readNumbers(output)
	if err != nil {
		return nil, err
	}
	tan, dt, shape, err := readNumbers(tangents[0])
	if err != nil {
		return nil, err
	}
	if !equalNumberShape(outShape, shape) {
		return nil, errs.ErrGradientShapeMismatch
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
	x, _, xShape, err := readNumbers(inputs[0])
	if err != nil {
		return nil, err
	}
	g, dt, shape, err := readNumbers(gradOutput)
	if err != nil {
		return nil, err
	}
	if !equalNumberShape(xShape, shape) {
		return nil, errs.ErrGradientShapeMismatch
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
	x, _, xShape, err := readNumbers(inputs[0])
	if err != nil {
		return nil, err
	}
	tan, dt, shape, err := readNumbers(tangents[0])
	if err != nil {
		return nil, err
	}
	if !equalNumberShape(xShape, shape) {
		return nil, errs.ErrGradientShapeMismatch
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
	y, _, yShape, err := readNumbers(output)
	if err != nil {
		return nil, err
	}
	if !equalNumberShape(yShape, shape) {
		return nil, errs.ErrGradientShapeMismatch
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
	y, _, yShape, err := readNumbers(output)
	if err != nil {
		return nil, err
	}
	if !equalNumberShape(yShape, shape) {
		return nil, errs.ErrGradientShapeMismatch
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
	y, _, yShape, err := readNumbers(output)
	if err != nil {
		return nil, err
	}
	if !equalNumberShape(yShape, shape) {
		return nil, errs.ErrGradientShapeMismatch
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
	y, _, yShape, err := readNumbers(output)
	if err != nil {
		return nil, err
	}
	if !equalNumberShape(yShape, shape) {
		return nil, errs.ErrGradientShapeMismatch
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
	y, _, yShape, err := readNumbers(output)
	if err != nil {
		return nil, err
	}
	if !equalNumberShape(yShape, shape) {
		return nil, errs.ErrGradientShapeMismatch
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
	y, _, yShape, err := readNumbers(output)
	if err != nil {
		return nil, err
	}
	if !equalNumberShape(yShape, shape) {
		return nil, errs.ErrGradientShapeMismatch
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
	g, _, gShape, err := readNumbers(gradOutput)
	if err != nil {
		return nil, err
	}
	outShape, err := broadcastShape(aShape, bShape)
	if err != nil {
		return nil, err
	}
	if !equalNumberShape(gShape, outShape) {
		return nil, errs.ErrGradientShapeMismatch
	}
	outNumel := int64(1)
	for _, d := range outShape {
		if d > 0 && outNumel > math.MaxInt64/d {
			return nil, errs.ErrShapeOverflow
		}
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
		if d > 0 && outNumel > math.MaxInt64/d {
			return nil, errs.ErrShapeOverflow
		}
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
	if atv != nil && len(atv) != len(a) {
		return nil, errs.ErrGradientShapeMismatch
	}
	if btv != nil && len(btv) != len(b) {
		return nil, errs.ErrGradientShapeMismatch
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
