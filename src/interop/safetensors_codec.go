package interop

import (
	"encoding/binary"
	"fmt"
	"math"

	"github.com/adhitiad/gotorch/src/dtype"
	"github.com/adhitiad/gotorch/src/errs"
	"github.com/adhitiad/gotorch/src/tensor"
)

func decodeSafetensorsTensor(entry SafetensorsTensor, raw []byte) (*tensor.Tensor, error) {
	elements, err := entry.Shape.Numel()
	if err != nil {
		return nil, err
	}
	want, err := checkedSafetensorsBytes(elements, entry.DType)
	if err != nil {
		return nil, err
	}
	if int64(len(raw)) != want {
		return nil, fmt.Errorf("%w: tensor %q payload is %d bytes, want %d", errs.ErrInvalidSerialization, entry.Name, len(raw), want)
	}
	dims := entry.Shape.Dims()
	switch entry.DType {
	case dtype.Bool:
		return tensor.From(decodeBoolValues(raw), dims...)
	case dtype.Int8:
		return tensor.From(decodeInt8Values(raw), dims...)
	case dtype.Uint8:
		return tensor.From(decodeUint8Values(raw), dims...)
	case dtype.Int16:
		return tensor.From(decodeInt16Values(raw), dims...)
	case dtype.Uint16:
		return tensor.From(decodeUint16Values(raw), dims...)
	case dtype.Int32:
		return tensor.From(decodeInt32Values(raw), dims...)
	case dtype.Uint32:
		return tensor.From(decodeUint32Values(raw), dims...)
	case dtype.Int64:
		return tensor.From(decodeInt64Values(raw), dims...)
	case dtype.Uint64:
		return tensor.From(decodeUint64Values(raw), dims...)
	case dtype.Float16:
		return tensor.From(decodeFloat16Values(raw), dims...)
	case dtype.BFloat16:
		return tensor.From(decodeBFloat16Values(raw), dims...)
	case dtype.Float32:
		return tensor.From(decodeFloat32Values(raw), dims...)
	case dtype.Float64:
		return tensor.From(decodeFloat64Values(raw), dims...)
	default:
		return nil, fmt.Errorf("%w: Safetensors dtype %s", errs.ErrUnsupportedDType, entry.DType)
	}
}

func decodeBoolValues(raw []byte) []bool {
	values := make([]bool, len(raw))
	for i := range values {
		values[i] = raw[i] != 0
	}
	return values
}

func decodeInt8Values(raw []byte) []int8 {
	values := make([]int8, len(raw))
	for i := range values {
		values[i] = int8(raw[i])
	}
	return values
}

func decodeUint8Values(raw []byte) []uint8 {
	return append([]uint8(nil), raw...)
}

func decodeInt16Values(raw []byte) []int16 {
	values := make([]int16, len(raw)/2)
	for i := range values {
		values[i] = int16(binary.LittleEndian.Uint16(raw[i*2:]))
	}
	return values
}

func decodeUint16Values(raw []byte) []uint16 {
	values := make([]uint16, len(raw)/2)
	for i := range values {
		values[i] = binary.LittleEndian.Uint16(raw[i*2:])
	}
	return values
}

func decodeInt32Values(raw []byte) []int32 {
	values := make([]int32, len(raw)/4)
	for i := range values {
		values[i] = int32(binary.LittleEndian.Uint32(raw[i*4:]))
	}
	return values
}

func decodeUint32Values(raw []byte) []uint32 {
	values := make([]uint32, len(raw)/4)
	for i := range values {
		values[i] = binary.LittleEndian.Uint32(raw[i*4:])
	}
	return values
}

func decodeInt64Values(raw []byte) []int64 {
	values := make([]int64, len(raw)/8)
	for i := range values {
		values[i] = int64(binary.LittleEndian.Uint64(raw[i*8:]))
	}
	return values
}

func decodeUint64Values(raw []byte) []uint64 {
	values := make([]uint64, len(raw)/8)
	for i := range values {
		values[i] = binary.LittleEndian.Uint64(raw[i*8:])
	}
	return values
}

func decodeFloat16Values(raw []byte) []tensor.Float16Bits {
	values := make([]tensor.Float16Bits, len(raw)/2)
	for i := range values {
		values[i] = tensor.Float16Bits(binary.LittleEndian.Uint16(raw[i*2:]))
	}
	return values
}

func decodeBFloat16Values(raw []byte) []tensor.BFloat16Bits {
	values := make([]tensor.BFloat16Bits, len(raw)/2)
	for i := range values {
		values[i] = tensor.BFloat16Bits(binary.LittleEndian.Uint16(raw[i*2:]))
	}
	return values
}

func decodeFloat32Values(raw []byte) []float32 {
	values := make([]float32, len(raw)/4)
	for i := range values {
		values[i] = math.Float32frombits(binary.LittleEndian.Uint32(raw[i*4:]))
	}
	return values
}

func decodeFloat64Values(raw []byte) []float64 {
	values := make([]float64, len(raw)/8)
	for i := range values {
		values[i] = math.Float64frombits(binary.LittleEndian.Uint64(raw[i*8:]))
	}
	return values
}
