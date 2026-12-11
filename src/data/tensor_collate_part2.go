package data

import (
	"context"
	"fmt"

	"github.com/adhitiad/gotorch/src/dtype"
	"github.com/adhitiad/gotorch/src/errs"
	"github.com/adhitiad/gotorch/src/ragged"
)

// CollateRaggedNumeric menyatukan field float setiap sampel menjadi
// ragged.Ragged (values float64 digabung, offsets kumulatif) untuk
// menghindari padding sama sekali. Hanya spec Float32/Float64 yang
// didukung di sini karena penyimpanan ragged TASK_4 adalah []float64;
// gunakan CollateNumericTensors untuk Int64.
func CollateRaggedNumeric(ctx context.Context, samples []Sample, indices []int64, specs []NumericFieldSpec) (*RaggedTensorBatch, error) {
	if err := checkContext(ctx); err != nil {
		return nil, err
	}
	if len(samples) == 0 {
		return nil, fmt.Errorf("%w: empty samples", errs.ErrInvalidArgument)
	}
	if len(indices) != len(samples) {
		return nil, fmt.Errorf("%w: %d samples but %d indices", errs.ErrInvalidArgument, len(samples), len(indices))
	}
	if len(specs) == 0 {
		return nil, fmt.Errorf("%w: at least one numeric field spec is required", errs.ErrInvalidArgument)
	}
	result := &RaggedTensorBatch{
		Indices: append([]int64(nil), indices...),
		Ragged:  make(map[string]ragged.Ragged, len(specs)),
		Lengths: make(map[string][]int64, len(specs)),
	}
	seen := make(map[string]bool, len(specs))
	for _, spec := range specs {
		if err := spec.Validate(); err != nil {
			return nil, err
		}
		if spec.DType == dtype.Int64 {
			return nil, fmt.Errorf("%w: ragged collate does not support int64 field %q; use CollateNumericTensors", errs.ErrInvalidArgument, spec.Name)
		}
		if seen[spec.Name] {
			return nil, fmt.Errorf("%w: duplicate numeric field %q", errs.ErrInvalidArgument, spec.Name)
		}
		seen[spec.Name] = true
		if err := checkContext(ctx); err != nil {
			return nil, err
		}
		offsets := make([]int64, 1, len(samples)+1)
		lengths := make([]int64, len(samples))
		var values []float64
		for position, sample := range samples {
			floats, _, err := numericSequence(sample, spec, position)
			if err != nil {
				return nil, err
			}
			start, count, err := sequenceWindow(len(floats), spec)
			if err != nil {
				return nil, fmt.Errorf("%w: sample %d", err, position)
			}
			values = append(values, floats[start:start+count]...)
			offsets = append(offsets, offsets[len(offsets)-1]+int64(count))
			lengths[position] = int64(count)
		}
		built := ragged.Ragged{DType: spec.DType, Offsets: offsets, Values: values}
		if err := built.Validate(); err != nil {
			return nil, fmt.Errorf("ragged field %q: %w", spec.Name, err)
		}
		result.Ragged[spec.Name] = built
		result.Lengths[spec.Name] = lengths
	}
	return result, nil
}
