package training

import (
	"context"
	"errors"
	"fmt"
	"io"

	"github.com/adhitiad/gotorch/src/data"
	"github.com/adhitiad/gotorch/src/errs"
)

// CollectSFTSamples mengumpulkan SFTSample dari satu lintasan loader.
// Setiap sampel dataset harus memiliki field "input_ids" dan "target_ids"
// bertipe []int64 (hasil collate loader tidak diubah; binding ini membaca
// sampel per sampel dari batch hasil collate).
func CollectSFTSamples(ctx context.Context, loader *data.DataLoader) ([]SFTSample, error) {
	if ctx == nil {
		return nil, context.Canceled
	}
	if loader == nil {
		return nil, fmt.Errorf("%w: nil data loader", errs.ErrInvalidArgument)
	}
	iterator, err := loader.Iterate(ctx)
	if err != nil {
		return nil, err
	}
	defer func() { _ = iterator.Close() }()

	var samples []SFTSample
	for {
		batch, err := iterator.Next(ctx)
		if errors.Is(err, io.EOF) {
			break
		}
		if err != nil {
			return nil, err
		}
		for _, sample := range batch.Samples() {
			inputValue, ok := sample.Value("input_ids")
			if !ok {
				return nil, fmt.Errorf("%w: sample has no input_ids field", errs.ErrInvalidArgument)
			}
			inputIDs, ok := inputValue.([]int64)
			if !ok {
				return nil, fmt.Errorf("%w: input_ids must be []int64", errs.ErrInvalidArgument)
			}
			targetValue, ok := sample.Value("target_ids")
			if !ok {
				return nil, fmt.Errorf("%w: sample has no target_ids field", errs.ErrInvalidArgument)
			}
			targetIDs, ok := targetValue.([]int64)
			if !ok {
				return nil, fmt.Errorf("%w: target_ids must be []int64", errs.ErrInvalidArgument)
			}
			samples = append(samples, SFTSample{
				InputIDs:  append([]int64(nil), inputIDs...),
				TargetIDs: append([]int64(nil), targetIDs...),
			})
		}
	}
	return samples, nil
}
