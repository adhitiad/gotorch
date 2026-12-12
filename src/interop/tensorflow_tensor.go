package interop

import (
	"encoding/binary"
	"fmt"
	"math"

	"github.com/adhitiad/gotorch/src/dtype"
	"github.com/adhitiad/gotorch/src/errs"
	"github.com/adhitiad/gotorch/src/tensor"
)

func parseTFTensorProto(r *pbReader, limits ONNXLimits) (*tfTensorData, error) {
	var (
		enumValue  int64
		shape      tfTensorShape
		hasShape   bool
		content    []byte
		floatVals  []float32
		doubleVals []float64
		intVals    []int64
		int64Vals  []int64
		boolVals   []bool
		halfVals   []int64
		uint32Vals []int64
		uint64Vals []int64
		count      int
	)
	err := r.subMessage("tensorflow TensorProto", func(inner *pbReader) error {
		for inner.pos < len(inner.data) {
			field, wire, err := inner.tag()
			if err != nil {
				return err
			}
			switch field {
			case 1: // dtype enum
				if wire != pbWireVarint {
					return fmt.Errorf("%w: TensorProto.dtype must be varint", errs.ErrInvalidSerialization)
				}
				v, err := inner.varint()
				if err != nil {
					return err
				}
				enumValue = int64(v)
			case 2: // tensor_shape
				if wire != pbWireBytes {
					return fmt.Errorf("%w: TensorProto.tensor_shape must be a message", errs.ErrInvalidSerialization)
				}
				shape, err = parseTFTensorShape(inner, limits)
				if err != nil {
					return err
				}
				hasShape = true
			case 4: // tensor_content
				if wire != pbWireBytes {
					return fmt.Errorf("%w: TensorProto.tensor_content must be bytes", errs.ErrInvalidSerialization)
				}
				content, err = inner.rawBytes(limits.MaxMessageBytes, "tensorflow tensor_content")
				if err != nil {
					return err
				}
			case 5: // float_val repeated float (packed)
				vals, err := readPackedFloat32s(inner, wire, &count, limits.MaxElements)
				if err != nil {
					return err
				}
				floatVals = append(floatVals, vals...)
			case 6: // double_val repeated double (packed)
				vals, err := readPackedFloat64s(inner, wire, &count, limits.MaxElements)
				if err != nil {
					return err
				}
				doubleVals = append(doubleVals, vals...)
			case 7: // int_val repeated int32 (packed varints)
				vals, err := readPackedVarints(inner, wire, &count, limits.MaxElements)
				if err != nil {
					return err
				}
				intVals = append(intVals, vals...)
			case 10: // int64_val repeated int64 (packed varints)
				vals, err := readPackedVarints(inner, wire, &count, limits.MaxElements)
				if err != nil {
					return err
				}
				int64Vals = append(int64Vals, vals...)
			case 11: // bool_val repeated bool (packed varints)
				vals, err := readPackedVarints(inner, wire, &count, limits.MaxElements)
				if err != nil {
					return err
				}
				for _, v := range vals {
					boolVals = append(boolVals, v != 0)
				}
			case 13: // half_val repeated uint32 (packed varints)
				vals, err := readPackedVarints(inner, wire, &count, limits.MaxElements)
				if err != nil {
					return err
				}
				halfVals = append(halfVals, vals...)
			case 16: // uint32_val repeated uint32 (packed varints)
				vals, err := readPackedVarints(inner, wire, &count, limits.MaxElements)
				if err != nil {
					return err
				}
				uint32Vals = append(uint32Vals, vals...)
			case 17: // uint64_val repeated uint64 (packed varints)
				vals, err := readPackedVarints(inner, wire, &count, limits.MaxElements)
				if err != nil {
					return err
				}
				uint64Vals = append(uint64Vals, vals...)
			default:
				if err := inner.skip(wire); err != nil {
					return err
				}
			}
		}
		return inner.done()
	})
	if err != nil {
		return nil, err
	}
	if !hasShape {
		shape = tfTensorShape{Dims: []int64{1}}
	}
	numel, err := tfCheckedNumel(shape, limits, "TensorFlow tensor")
	if err != nil {
		return nil, err
	}
	return &tfTensorData{
		enumValue:  enumValue,
		dims:       append([]int64(nil), shape.Dims...),
		numel:      numel,
		content:    content,
		floatVals:  floatVals,
		doubleVals: doubleVals,
		intVals:    intVals,
		int64Vals:  int64Vals,
		boolVals:   boolVals,
		halfVals:   halfVals,
		uint32Vals: uint32Vals,
		uint64Vals: uint64Vals,
	}, nil
}

func buildTFTensor(dt dtype.DType, dims []int64, numel int64, content []byte,
	floatVals []float32, doubleVals []float64, intVals, int64Vals []int64, boolVals []bool, halfVals []int64, uint32Vals, uint64Vals []int64) (*tensor.Tensor, error) {
	elemSize := tfTensorElementSize(dt)
	if elemSize == 0 {
		return nil, fmt.Errorf("%w: TensorFlow dtype %s unsupported", errs.ErrUnsupportedDType, dt)
	}
	if content != nil {
		if int64(len(content)) != numel*elemSize {
			return nil, fmt.Errorf("%w: TensorFlow tensor_content has %d bytes, want %d for shape %v dtype %s", errs.ErrInvalidSerialization, len(content), numel*elemSize, dims, dt)
		}
		return decodeTFRawContent(dt, dims, content)
	}
	// Jalur repeated-field: jumlah nilai harus sama dengan numel bentuk.
	switch dt {
	case dtype.Float32:
		if int64(len(floatVals)) != numel {
			return nil, fmt.Errorf("%w: TensorProto float_val count %d, want %d", errs.ErrInvalidSerialization, len(floatVals), numel)
		}
		return tensor.From(floatVals, dims...)
	case dtype.Float64:
		if int64(len(doubleVals)) != numel {
			return nil, fmt.Errorf("%w: TensorProto double_val count %d, want %d", errs.ErrInvalidSerialization, len(doubleVals), numel)
		}
		return tensor.From(doubleVals, dims...)
	case dtype.Int32:
		if int64(len(intVals)) != numel {
			return nil, fmt.Errorf("%w: TensorProto int_val count %d, want %d", errs.ErrInvalidSerialization, len(intVals), numel)
		}
		values := make([]int32, len(intVals))
		for i, v := range intVals {
			values[i] = int32(v)
		}
		return tensor.From(values, dims...)
	case dtype.Int64:
		if int64(len(int64Vals)) != numel {
			return nil, fmt.Errorf("%w: TensorProto int64_val count %d, want %d", errs.ErrInvalidSerialization, len(int64Vals), numel)
		}
		return tensor.From(int64Vals, dims...)
	case dtype.Bool:
		if int64(len(boolVals)) != numel {
			return nil, fmt.Errorf("%w: TensorProto bool_val count %d, want %d", errs.ErrInvalidSerialization, len(boolVals), numel)
		}
		return tensor.From(boolVals, dims...)
	case dtype.Float16:
		if int64(len(halfVals)) != numel {
			return nil, fmt.Errorf("%w: TensorProto half_val count %d, want %d", errs.ErrInvalidSerialization, len(halfVals), numel)
		}
		values := make([]tensor.Float16Bits, len(halfVals))
		for i, v := range halfVals {
			values[i] = tensor.Float16Bits(uint16(v))
		}
		return tensor.From(values, dims...)
	case dtype.Uint32:
		if int64(len(uint32Vals)) != numel {
			return nil, fmt.Errorf("%w: TensorProto uint32_val count %d, want %d", errs.ErrInvalidSerialization, len(uint32Vals), numel)
		}
		values := make([]uint32, len(uint32Vals))
		for i, v := range uint32Vals {
			values[i] = uint32(v)
		}
		return tensor.From(values, dims...)
	case dtype.Uint64:
		if int64(len(uint64Vals)) != numel {
			return nil, fmt.Errorf("%w: TensorProto uint64_val count %d, want %d", errs.ErrInvalidSerialization, len(uint64Vals), numel)
		}
		values := make([]uint64, len(uint64Vals))
		for i, v := range uint64Vals {
			values[i] = uint64(v)
		}
		return tensor.From(values, dims...)
	default:
		return nil, fmt.Errorf("%w: TensorFlow dtype %s requires tensor_content in this subset", errs.ErrUnsupportedDType, dt)
	}
}

func decodeTFRawContent(dt dtype.DType, dims []int64, content []byte) (*tensor.Tensor, error) {
	switch dt {
	case dtype.Float32:
		values := make([]float32, len(content)/4)
		for i := range values {
			values[i] = math.Float32frombits(binary.LittleEndian.Uint32(content[i*4:]))
		}
		return tensor.From(values, dims...)
	case dtype.Float64:
		values := make([]float64, len(content)/8)
		for i := range values {
			values[i] = math.Float64frombits(binary.LittleEndian.Uint64(content[i*8:]))
		}
		return tensor.From(values, dims...)
	case dtype.Int32:
		values := make([]int32, len(content)/4)
		for i := range values {
			values[i] = int32(binary.LittleEndian.Uint32(content[i*4:]))
		}
		return tensor.From(values, dims...)
	case dtype.Int64:
		values := make([]int64, len(content)/8)
		for i := range values {
			values[i] = int64(binary.LittleEndian.Uint64(content[i*8:]))
		}
		return tensor.From(values, dims...)
	case dtype.Uint8:
		values := make([]uint8, len(content))
		copy(values, content)
		return tensor.From(values, dims...)
	case dtype.Int8:
		values := make([]int8, len(content))
		for i, b := range content {
			values[i] = int8(b)
		}
		return tensor.From(values, dims...)
	case dtype.Uint16:
		values := make([]uint16, len(content)/2)
		for i := range values {
			values[i] = binary.LittleEndian.Uint16(content[i*2:])
		}
		return tensor.From(values, dims...)
	case dtype.Int16:
		values := make([]int16, len(content)/2)
		for i := range values {
			values[i] = int16(binary.LittleEndian.Uint16(content[i*2:]))
		}
		return tensor.From(values, dims...)
	case dtype.Uint32:
		values := make([]uint32, len(content)/4)
		for i := range values {
			values[i] = binary.LittleEndian.Uint32(content[i*4:])
		}
		return tensor.From(values, dims...)
	case dtype.Uint64:
		values := make([]uint64, len(content)/8)
		for i := range values {
			values[i] = binary.LittleEndian.Uint64(content[i*8:])
		}
		return tensor.From(values, dims...)
	case dtype.Float16:
		values := make([]tensor.Float16Bits, len(content)/2)
		for i := range values {
			values[i] = tensor.Float16Bits(binary.LittleEndian.Uint16(content[i*2:]))
		}
		return tensor.From(values, dims...)
	case dtype.BFloat16:
		values := make([]tensor.BFloat16Bits, len(content)/2)
		for i := range values {
			values[i] = tensor.BFloat16Bits(binary.LittleEndian.Uint16(content[i*2:]))
		}
		return tensor.From(values, dims...)
	case dtype.Bool:
		values := make([]bool, len(content))
		for i, b := range content {
			if b > 1 {
				return nil, fmt.Errorf("%w: TensorFlow bool tensor_content byte %d is not 0 or 1", errs.ErrInvalidSerialization, i)
			}
			values[i] = b != 0
		}
		return tensor.From(values, dims...)
	default:
		return nil, fmt.Errorf("%w: TensorFlow dtype %s unsupported in frozen-graph subset", errs.ErrUnsupportedDType, dt)
	}
}
