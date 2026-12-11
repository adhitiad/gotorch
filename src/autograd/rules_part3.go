package autograd

import (
	"context"
	"fmt"

	"github.com/adhitiad/gotorch/src/errs"
	"github.com/adhitiad/gotorch/src/tensor"
)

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
