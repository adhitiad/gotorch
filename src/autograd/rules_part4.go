package autograd

import (
	"context"
	"math"

	"github.com/adhitiad/gotorch/src/errs"
	"github.com/adhitiad/gotorch/src/tensor"
)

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
