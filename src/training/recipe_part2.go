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
// Dua kontrak field sampel didukung:
//
//   - Kontrak collate T34.1: "input_ids" []int64, "labels" []int64
//     sejajar posisi (data.LabelIgnoreIndex untuk prompt dan padding),
//     "prompt_len" int64 opsional, dan "attention_mask" []int64
//     opsional. InputIDs adalah token sebelum batas prompt, TargetIDs
//     adalah token nyata sesudahnya; padding batch diabaikan. Konsistensi
//     label terhadap input_ids dan prompt_len divalidasi dan record yang
//     bertentangan ditolak.
//   - Kontrak legacy: "input_ids" dan "target_ids" []int64 terpisah,
//     dipakai apa adanya.
//
// Binding ini membaca sampel per sampel dari batch hasil collate.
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
			collected, err := collectOneSFTSample(sample)
			if err != nil {
				return nil, err
			}
			samples = append(samples, collected)
		}
	}
	return samples, nil
}

func collectOneSFTSample(sample data.Sample) (SFTSample, error) {
	inputValue, ok := sample.Value("input_ids")
	if !ok {
		return SFTSample{}, fmt.Errorf("%w: sample has no input_ids field", errs.ErrInvalidArgument)
	}
	inputIDs, ok := inputValue.([]int64)
	if !ok {
		return SFTSample{}, fmt.Errorf("%w: input_ids must be []int64", errs.ErrInvalidArgument)
	}
	if labelsValue, hasLabels := sample.Value("labels"); hasLabels && labelsValue != nil {
		return collectLabeledSFTSample(sample, inputIDs, labelsValue)
	}
	targetValue, ok := sample.Value("target_ids")
	if !ok {
		return SFTSample{}, fmt.Errorf("%w: sample has no target_ids field", errs.ErrInvalidArgument)
	}
	targetIDs, ok := targetValue.([]int64)
	if !ok {
		return SFTSample{}, fmt.Errorf("%w: target_ids must be []int64", errs.ErrInvalidArgument)
	}
	return SFTSample{
		InputIDs:  append([]int64(nil), inputIDs...),
		TargetIDs: append([]int64(nil), targetIDs...),
	}, nil
}

func collectLabeledSFTSample(sample data.Sample, inputIDs []int64, labelsValue any) (SFTSample, error) {
	labels, ok := labelsValue.([]int64)
	if !ok {
		return SFTSample{}, fmt.Errorf("%w: labels must be []int64", errs.ErrInvalidArgument)
	}
	if len(labels) != len(inputIDs) {
		return SFTSample{}, fmt.Errorf("%w: labels length %d != input_ids length %d", errs.ErrInvalidArgument, len(labels), len(inputIDs))
	}
	promptLen := -1
	if value, ok := sample.Value("prompt_len"); ok && value != nil {
		l, ok := value.(int64)
		if !ok {
			return SFTSample{}, fmt.Errorf("%w: prompt_len must be int64", errs.ErrInvalidArgument)
		}
		promptLen = int(l)
	}
	realLen := len(inputIDs)
	if value, ok := sample.Value("attention_mask"); ok && value != nil {
		attention, ok := value.([]int64)
		if !ok {
			return SFTSample{}, fmt.Errorf("%w: attention_mask must be []int64", errs.ErrInvalidArgument)
		}
		if len(attention) != len(inputIDs) {
			return SFTSample{}, fmt.Errorf("%w: attention_mask length %d != input_ids length %d", errs.ErrInvalidArgument, len(attention), len(inputIDs))
		}
		if !isRightPaddedAttention(attention) {
			return SFTSample{}, fmt.Errorf("%w: attention_mask is not right-padded (1s then 0s)", errs.ErrInvalidArgument)
		}
		realLen = 0
		for _, a := range attention {
			if a != 0 && a != 1 {
				return SFTSample{}, fmt.Errorf("%w: attention_mask value %d is not 0/1", errs.ErrInvalidArgument, a)
			}
			realLen += int(a)
		}
	}
	if promptLen < 0 {
		promptLen = 0
		for promptLen < len(labels) && labels[promptLen] == data.LabelIgnoreIndex {
			promptLen++
		}
	} else if promptLen > realLen {
		return SFTSample{}, fmt.Errorf("%w: prompt_len %d exceeds real length %d", errs.ErrInvalidArgument, promptLen, realLen)
	}
	for i := 0; i < promptLen; i++ {
		if labels[i] != data.LabelIgnoreIndex {
			return SFTSample{}, fmt.Errorf("%w: label at prompt position %d is %d, want ignore index", errs.ErrInvalidArgument, i, labels[i])
		}
	}
	for i := promptLen; i < realLen; i++ {
		if labels[i] != inputIDs[i] {
			return SFTSample{}, fmt.Errorf("%w: completion label at %d is %d, want input id %d", errs.ErrInvalidArgument, i, labels[i], inputIDs[i])
		}
	}
	if promptLen == 0 {
		return SFTSample{}, fmt.Errorf("%w: labeled sample has empty prompt", errs.ErrInvalidArgument)
	}
	if realLen <= promptLen {
		return SFTSample{}, fmt.Errorf("%w: labeled sample has empty completion", errs.ErrInvalidArgument)
	}
	return SFTSample{
		InputIDs:  append([]int64(nil), inputIDs[:promptLen]...),
		TargetIDs: append([]int64(nil), inputIDs[promptLen:realLen]...),
	}, nil
}
