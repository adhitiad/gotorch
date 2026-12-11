package nn

import (
	"context"

	"github.com/adhitiad/gotorch/src/errs"
	"github.com/adhitiad/gotorch/src/tensor"
)

func concatTimePrefixData(sequence, prompt tensorData) (tensorData, error) {
	batch, length, columns, err := concatLayout(sequence.dims, prompt.dims)
	if err != nil {
		return tensorData{}, err
	}
	promptLength := int(prompt.dims[0])
	total := promptLength + length
	values := make([]float64, batch*total*columns)
	for row := 0; row < batch; row++ {
		base := row * total * columns
		copy(values[base:base+promptLength*columns], prompt.values)
		copy(values[base+promptLength*columns:base+total*columns], sequence.values[row*length*columns:(row+1)*length*columns])
	}
	return sequence.withValues(values).withDims([]int64{int64(batch), int64(total), int64(columns)}), nil
}

func concatTimePrefixBackward(ctx context.Context, gradOutput *tensor.Tensor, inputs []*tensor.Tensor, _ *tensor.Tensor) ([]*tensor.Tensor, error) {
	if len(inputs) != 2 {
		return nil, errs.ErrInvalidArgument
	}
	grad, err := dataOf(gradOutput)
	if err != nil {
		return nil, err
	}
	sequence, err := dataOf(inputs[0])
	if err != nil {
		return nil, err
	}
	prompt, err := dataOf(inputs[1])
	if err != nil {
		return nil, err
	}
	batch, length, columns, err := concatLayout(sequence.dims, prompt.dims)
	if err != nil {
		return nil, err
	}
	promptLength := int(prompt.dims[0])
	total := promptLength + length
	if len(grad.values) != batch*total*columns {
		return nil, errs.ErrGradientShapeMismatch
	}
	sequenceValues := make([]float64, batch*length*columns)
	promptValues := make([]float64, promptLength*columns)
	for row := 0; row < batch; row++ {
		base := row * total * columns
		copy(sequenceValues[row*length*columns:(row+1)*length*columns], grad.values[base+promptLength*columns:base+total*columns])
		for index := range promptValues {
			promptValues[index] += grad.values[base+index]
		}
	}
	return tensorResultsCtx(ctx,
		sequence.withValues(sequenceValues),
		prompt.withValues(promptValues),
	)
}

func concatLayout(prefixDims, promptDims []int64) (int, int, int, error) {
	if len(prefixDims) != 3 || len(promptDims) != 2 || prefixDims[2] != promptDims[1] {
		return 0, 0, 0, errs.ErrInvalidShape
	}
	count, err := elementCount(prefixDims)
	if err != nil {
		return 0, 0, 0, err
	}
	if prefixDims[2] <= 0 || int64(count)%prefixDims[2] != 0 {
		return 0, 0, 0, errs.ErrInvalidShape
	}
	batchLength := int64(count) / prefixDims[2]
	if prefixDims[1] <= 0 || batchLength%prefixDims[1] != 0 {
		return 0, 0, 0, errs.ErrInvalidShape
	}
	return int(batchLength / prefixDims[1]), int(prefixDims[1]), int(prefixDims[2]), nil
}
