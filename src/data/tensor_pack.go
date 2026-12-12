package data

import (
	"context"
	"errors"
	"fmt"
	"math"
	"sync"

	"github.com/adhitiad/gotorch/src/dtype"
	"github.com/adhitiad/gotorch/src/errs"
	"github.com/adhitiad/gotorch/src/tensor"
)

// PackedTensorBatch adalah hasil PackNumericTensors: setiap field numerik
// dirangkai menjadi satu baris [1, total] tanpa padding, disertai offsets
// int64 [n+1] (batas tiap sampel) dan position_ids int64 per field
// (posisi dalam sampel asal). Tensor dimiliki hasil dan harus ditutup.
type PackedTensorBatch struct {
	Indices     []int64
	Tensors     map[string]*tensor.Tensor
	Offsets     map[string]*tensor.Tensor
	PositionIDs map[string]*tensor.Tensor
	Lengths     map[string][]int64

	mu     sync.Mutex
	closed bool
}

// Len mengembalikan jumlah sampel yang dirangkai. Batch nil berpanjang nol.
func (b *PackedTensorBatch) Len() int {
	if b == nil {
		return 0
	}
	return len(b.Indices)
}

// Close menutup semua tensor yang dimiliki. Idempoten dan aman untuk
// pemanggilan konkuren.
func (b *PackedTensorBatch) Close() error {
	if b == nil {
		return nil
	}
	b.mu.Lock()
	defer b.mu.Unlock()
	if b.closed {
		return nil
	}
	b.closed = true
	var combined error
	for _, groups := range []map[string]*tensor.Tensor{b.Tensors, b.Offsets, b.PositionIDs} {
		for _, t := range groups {
			if err := t.Close(); err != nil {
				combined = errors.Join(combined, err)
			}
		}
	}
	return combined
}

// PackNumericTensors merangkai field numerik setiap sampel menjadi satu
// baris contiguous per field (tanpa padding antar-sampel), cocok untuk
// sequence packing training bahasa. Truncation per spec diterapkan sama
// seperti CollateNumericTensors. maxTotalLength positif membatasi total
// elemen hasil packing per field; sampel tidak pernah dipotong oleh
// packing itu sendiri melebihi kebijakan spec.
func PackNumericTensors(ctx context.Context, samples []Sample, indices []int64, specs []NumericFieldSpec, maxTotalLength int) (*PackedTensorBatch, error) {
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
	if maxTotalLength < 0 {
		return nil, fmt.Errorf("%w: negative max packed length %d", errs.ErrInvalidArgument, maxTotalLength)
	}
	seen := make(map[string]bool, len(specs))
	for _, spec := range specs {
		if err := spec.Validate(); err != nil {
			return nil, err
		}
		if seen[spec.Name] {
			return nil, fmt.Errorf("%w: duplicate numeric field %q", errs.ErrInvalidArgument, spec.Name)
		}
		seen[spec.Name] = true
	}

	result := &PackedTensorBatch{
		Indices:     append([]int64(nil), indices...),
		Tensors:     make(map[string]*tensor.Tensor, len(specs)),
		Offsets:     make(map[string]*tensor.Tensor, len(specs)),
		PositionIDs: make(map[string]*tensor.Tensor, len(specs)),
		Lengths:     make(map[string][]int64, len(specs)),
	}
	cleanupOnError := func(err error) (*PackedTensorBatch, error) {
		_ = result.Close()
		return nil, err
	}

	for _, spec := range specs {
		if err := checkContext(ctx); err != nil {
			return cleanupOnError(err)
		}
		lengths := make([]int64, len(samples))
		offsets := make([]int64, 1, len(samples)+1)
		var total int
		var flatFloats []float64
		var flatInts []int64
		var positions []int64
		for position, sample := range samples {
			floats, ints, err := numericSequence(sample, spec, position)
			if err != nil {
				return cleanupOnError(err)
			}
			length := len(floats)
			if spec.DType == dtype.Int64 {
				length = len(ints)
			}
			start, count, err := sequenceWindow(length, spec)
			if err != nil {
				return cleanupOnError(fmt.Errorf("%w: sample %d", err, position))
			}
			if count > 0 && total > math.MaxInt-count {
				return cleanupOnError(fmt.Errorf("%w: packed length overflow", errs.ErrInvalidArgument))
			}
			total += count
			if maxTotalLength > 0 && total > maxTotalLength {
				return cleanupOnError(fmt.Errorf("%w: packed field %q exceeds max total length %d", errs.ErrInvalidArgument, spec.Name, maxTotalLength))
			}
			if spec.DType == dtype.Int64 {
				flatInts = append(flatInts, ints[start:start+count]...)
			} else {
				flatFloats = append(flatFloats, floats[start:start+count]...)
			}
			for j := 0; j < count; j++ {
				positions = append(positions, int64(j))
			}
			lengths[position] = int64(count)
			offsets = append(offsets, offsets[len(offsets)-1]+int64(count))
		}
		result.Lengths[spec.Name] = lengths

		var fieldTensor *tensor.Tensor
		var err error
		if spec.DType == dtype.Int64 {
			fieldTensor, err = tensor.From(flatInts, 1, int64(total))
		} else {
			fieldTensor, err = floatTensor(spec.DType, flatFloats, 1, total)
		}
		if err != nil {
			return cleanupOnError(fmt.Errorf("build packed tensor %q: %w", spec.Name, err))
		}
		result.Tensors[spec.Name] = fieldTensor

		offsetTensor, err := tensor.From(offsets, int64(len(offsets)))
		if err != nil {
			return cleanupOnError(fmt.Errorf("build offsets tensor %q: %w", spec.Name, err))
		}
		result.Offsets[spec.Name] = offsetTensor

		positionTensor, err := tensor.From(positions, 1, int64(total))
		if err != nil {
			return cleanupOnError(fmt.Errorf("build position_ids tensor %q: %w", spec.Name, err))
		}
		result.PositionIDs[spec.Name] = positionTensor
	}
	return result, nil
}
