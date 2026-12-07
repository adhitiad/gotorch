package data

import (
	"context"
	"errors"
	"fmt"
	"math"

	"github.com/adhitiad/gotorch/src/dtype"
	"github.com/adhitiad/gotorch/src/errs"
	"github.com/adhitiad/gotorch/src/ragged"
	"github.com/adhitiad/gotorch/src/tensor"
)

// PaddingSide menentukan sisi padding pada collate tensor.
type PaddingSide string

const (
	// PaddingRight menempatkan padding setelah sekuens (default).
	PaddingRight PaddingSide = "right"
	// PaddingLeft menempatkan padding sebelum sekuens.
	PaddingLeft PaddingSide = "left"
)

// IsValid melaporkan apakah sisi padding dikenal (termasuk kosong = right).
func (s PaddingSide) IsValid() bool {
	switch s {
	case "", PaddingRight, PaddingLeft:
		return true
	default:
		return false
	}
}

func (s PaddingSide) normalized() PaddingSide {
	if s == "" {
		return PaddingRight
	}
	return s
}

// NumericFieldSpec mendeskripsikan satu field numerik yang di-stack oleh
// collate tensor. DType harus Float32, Float64, atau Int64. Nilai sampel
// yang diterima: []float32/[]float64 untuk dtype float, []int64/[]int untuk
// Int64. MaxLength nol berarti tanpa truncation; bila positif, Truncate
// memilih kebijakan (kosong berarti TruncateEnd).
type NumericFieldSpec struct {
	Name      string
	DType     dtype.DType
	PadValue  float64
	Padding   PaddingSide
	MaxLength int
	Truncate  TruncationPolicy
}

// Validate memeriksa spesifikasi field numerik.
func (s NumericFieldSpec) Validate() error {
	if s.Name == "" {
		return fmt.Errorf("%w: numeric field name must not be empty", errs.ErrInvalidArgument)
	}
	switch s.DType {
	case dtype.Float32, dtype.Float64, dtype.Int64:
	default:
		return fmt.Errorf("%w: numeric field %q unsupported dtype %v (want float32, float64, or int64)", errs.ErrInvalidArgument, s.Name, s.DType)
	}
	if !s.Padding.IsValid() {
		return fmt.Errorf("%w: numeric field %q unknown padding side %q", errs.ErrInvalidArgument, s.Name, s.Padding)
	}
	if s.MaxLength < 0 {
		return fmt.Errorf("%w: numeric field %q negative max length %d", errs.ErrInvalidArgument, s.Name, s.MaxLength)
	}
	if s.Truncate != "" && !s.Truncate.IsValid() {
		return fmt.Errorf("%w: numeric field %q unknown truncation policy %q", errs.ErrInvalidArgument, s.Name, s.Truncate)
	}
	if s.DType == dtype.Int64 && (s.PadValue != math.Trunc(s.PadValue) || s.PadValue < -9223372036854775808.0 || s.PadValue >= 9223372036854775808.0) {
		return fmt.Errorf("%w: numeric field %q pad value %v is not an int64", errs.ErrInvalidArgument, s.Name, s.PadValue)
	}
	return nil
}

func (s NumericFieldSpec) truncatePolicy() TruncationPolicy {
	if s.Truncate == "" {
		return TruncateEnd
	}
	return s.Truncate
}

// TensorBatch adalah hasil CollateNumericTensors: tensor [batch, maxLen]
// per field, mask int64 [batch, maxLen] (1 = token asli), panjang terpotong
// per sampel, dan indeks sumber asli. Tensor dimiliki hasil ini dan harus
// ditutup dengan Close.
type TensorBatch struct {
	Indices []int64
	Tensors map[string]*tensor.Tensor
	Masks   map[string]*tensor.Tensor
	Lengths map[string][]int64

	closed bool
}

// Len mengembalikan ukuran batch. Batch nil memiliki panjang nol.
func (b *TensorBatch) Len() int {
	if b == nil {
		return 0
	}
	return len(b.Indices)
}

// Tensor mengembalikan tensor field bernama, bila ada.
func (b *TensorBatch) Tensor(name string) (*tensor.Tensor, bool) {
	if b == nil || b.Tensors == nil {
		return nil, false
	}
	t, ok := b.Tensors[name]
	return t, ok
}

// Mask mengembalikan mask field bernama, bila ada.
func (b *TensorBatch) Mask(name string) (*tensor.Tensor, bool) {
	if b == nil || b.Masks == nil {
		return nil, false
	}
	t, ok := b.Masks[name]
	return t, ok
}

// Close menutup semua tensor yang dimiliki. Idempoten.
func (b *TensorBatch) Close() error {
	if b == nil || b.closed {
		return nil
	}
	b.closed = true
	var combined error
	for _, t := range b.Tensors {
		if err := t.Close(); err != nil {
			combined = errors.Join(combined, err)
		}
	}
	for _, t := range b.Masks {
		if err := t.Close(); err != nil {
			combined = errors.Join(combined, err)
		}
	}
	return combined
}

// numericSequence mengekstrak satu field numerik sampel sebagai []float64
// (dtype float) atau []int64 (dtype Int64). Slice hasil untuk dtype yang
// sama persis dengan tipe sumber dipinjam (read-only); konversi mengalokasi.
func numericSequence(sample Sample, spec NumericFieldSpec, position int) (floats []float64, ints []int64, err error) {
	value, ok := sample.Value(spec.Name)
	if !ok || value == nil {
		return nil, nil, fmt.Errorf("%w: sample %d missing numeric field %q", errs.ErrInvalidArgument, position, spec.Name)
	}
	switch spec.DType {
	case dtype.Float32, dtype.Float64:
		switch typed := value.(type) {
		case []float64:
			return typed, nil, nil
		case []float32:
			converted := make([]float64, len(typed))
			for i, item := range typed {
				converted[i] = float64(item)
			}
			return converted, nil, nil
		default:
			return nil, nil, fmt.Errorf("%w: sample %d field %q want []float32 or []float64, got %T", errs.ErrInvalidArgument, position, spec.Name, value)
		}
	case dtype.Int64:
		switch typed := value.(type) {
		case []int64:
			return nil, typed, nil
		case []int:
			converted := make([]int64, len(typed))
			for i, item := range typed {
				converted[i] = int64(item)
			}
			return nil, converted, nil
		default:
			return nil, nil, fmt.Errorf("%w: sample %d field %q want []int64 or []int, got %T", errs.ErrInvalidArgument, position, spec.Name, value)
		}
	default:
		return nil, nil, fmt.Errorf("%w: numeric field %q unsupported dtype %v", errs.ErrInvalidArgument, spec.Name, spec.DType)
	}
}

// sequenceWindow menghitung (start, count) setelah truncation per spec.
func sequenceWindow(length int, spec NumericFieldSpec) (int, int, error) {
	if spec.MaxLength <= 0 || length <= spec.MaxLength {
		return 0, length, nil
	}
	switch spec.truncatePolicy() {
	case TruncateNone:
		return 0, 0, fmt.Errorf("%w: numeric field %q length %d exceeds max %d", errs.ErrInvalidArgument, spec.Name, length, spec.MaxLength)
	case TruncateStart:
		return length - spec.MaxLength, spec.MaxLength, nil
	default: // TruncateEnd
		return 0, spec.MaxLength, nil
	}
}

func checkedBatchElements(batch, width int) (int, error) {
	if width == 0 {
		return 0, nil
	}
	if int64(batch) > math.MaxInt64/int64(width) {
		return 0, fmt.Errorf("%w: tensor element count overflow", errs.ErrInvalidArgument)
	}
	return batch * width, nil
}

func floatTensor(dt dtype.DType, flat []float64, batch, width int) (*tensor.Tensor, error) {
	switch dt {
	case dtype.Float64:
		return tensor.From(flat, int64(batch), int64(width))
	case dtype.Float32:
		converted := make([]float32, len(flat))
		for i, item := range flat {
			converted[i] = float32(item)
		}
		return tensor.From(converted, int64(batch), int64(width))
	default:
		return nil, fmt.Errorf("%w: unsupported float dtype %v", errs.ErrInvalidArgument, dt)
	}
}

// CollateNumericTensors men-stack field numerik setiap sampel menjadi
// tensor [batch, maxLen] dengan padding eksplisit (sisi dan nilai dari
// spec) dan mask int64 pendamping. Samples kosong dan indices yang tidak
// sejajar ditolak. Semua tensor pada hasil gagal di tengah jalan ditutup
// sebelum error dikembalikan.
func CollateNumericTensors(ctx context.Context, samples []Sample, indices []int64, specs []NumericFieldSpec) (*TensorBatch, error) {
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

	result := &TensorBatch{
		Indices: append([]int64(nil), indices...),
		Tensors: make(map[string]*tensor.Tensor, len(specs)),
		Masks:   make(map[string]*tensor.Tensor, len(specs)),
		Lengths: make(map[string][]int64, len(specs)),
	}
	cleanupOnError := func(err error) (*TensorBatch, error) {
		_ = result.Close()
		return nil, err
	}

	for _, spec := range specs {
		if err := checkContext(ctx); err != nil {
			return cleanupOnError(err)
		}
		type window struct {
			start, count int
			floats       []float64
			ints         []int64
		}
		windows := make([]window, len(samples))
		maxLen := 0
		lengths := make([]int64, len(samples))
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
			windows[position] = window{start: start, count: count, floats: floats, ints: ints}
			lengths[position] = int64(count)
			if count > maxLen {
				maxLen = count
			}
		}
		result.Lengths[spec.Name] = lengths

		elements, err := checkedBatchElements(len(samples), maxLen)
		if err != nil {
			return cleanupOnError(err)
		}
		maskFlat := make([]int64, elements)
		leftPad := spec.Padding.normalized() == PaddingLeft
		var fieldTensor *tensor.Tensor
		if spec.DType == dtype.Int64 {
			flat := make([]int64, elements)
			pad := int64(spec.PadValue)
			for i := range flat {
				flat[i] = pad
			}
			for position, w := range windows {
				offset := position * maxLen
				if leftPad {
					offset += maxLen - w.count
				}
				copy(flat[offset:offset+w.count], w.ints[w.start:w.start+w.count])
				for j := 0; j < w.count; j++ {
					maskFlat[offset+j] = 1
				}
			}
			fieldTensor, err = tensor.From(flat, int64(len(samples)), int64(maxLen))
			if err != nil {
				return cleanupOnError(fmt.Errorf("build int64 tensor %q: %w", spec.Name, err))
			}
		} else {
			flat := make([]float64, elements)
			for i := range flat {
				flat[i] = spec.PadValue
			}
			for position, w := range windows {
				offset := position * maxLen
				if leftPad {
					offset += maxLen - w.count
				}
				copy(flat[offset:offset+w.count], w.floats[w.start:w.start+w.count])
				for j := 0; j < w.count; j++ {
					maskFlat[offset+j] = 1
				}
			}
			fieldTensor, err = floatTensor(spec.DType, flat, len(samples), maxLen)
			if err != nil {
				return cleanupOnError(fmt.Errorf("build float tensor %q: %w", spec.Name, err))
			}
		}
		result.Tensors[spec.Name] = fieldTensor
		maskTensor, err := tensor.From(maskFlat, int64(len(samples)), int64(maxLen))
		if err != nil {
			return cleanupOnError(fmt.Errorf("build mask tensor %q: %w", spec.Name, err))
		}
		result.Masks[spec.Name] = maskTensor
	}
	return result, nil
}

// RaggedTensorBatch adalah hasil CollateRaggedNumeric: satu ragged.Ragged
// per field (elemen skalar per token, InnerDims kosong) tanpa padding.
type RaggedTensorBatch struct {
	Indices []int64
	Ragged  map[string]ragged.Ragged
	Lengths map[string][]int64
}

// Len mengembalikan ukuran batch. Batch nil memiliki panjang nol.
func (b *RaggedTensorBatch) Len() int {
	if b == nil {
		return 0
	}
	return len(b.Indices)
}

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
