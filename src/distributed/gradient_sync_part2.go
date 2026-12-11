package distributed

import (
	"encoding/binary"
	"fmt"
	"math"

	"github.com/adhitiad/gotorch/src/dtype"
	"github.com/adhitiad/gotorch/src/errs"
	"github.com/adhitiad/gotorch/src/tensor"
)

func readFloatTensorBytes(value *tensor.Tensor) ([]byte, error) {
	metadata, err := value.Metadata()
	if err != nil {
		return nil, err
	}
	switch metadata.DType() {
	case dtype.Float32:
		values, err := tensor.Read[float32](value)
		if err != nil {
			return nil, err
		}
		data := make([]byte, len(values)*4)
		for index, item := range values {
			binary.LittleEndian.PutUint32(data[index*4:], math.Float32bits(item))
		}
		return data, nil
	case dtype.Float64:
		values, err := tensor.Read[float64](value)
		if err != nil {
			return nil, err
		}
		data := make([]byte, len(values)*8)
		for index, item := range values {
			binary.LittleEndian.PutUint64(data[index*8:], math.Float64bits(item))
		}
		return data, nil
	default:
		return nil, fmt.Errorf("%w: dtype %s", errs.ErrUnsupportedDType, metadata.DType())
	}
}

func tensorFromFloatBytes(elementType dtype.DType, shape []int64, data []byte) (*tensor.Tensor, error) {
	result, err := tensor.NewTensor(elementType, shape...)
	if err != nil {
		return nil, err
	}
	switch elementType {
	case dtype.Float32:
		values := make([]float32, len(data)/4)
		for index := range values {
			values[index] = math.Float32frombits(binary.LittleEndian.Uint32(data[index*4:]))
		}
		if err := tensor.Write(result, values); err != nil {
			result.Close()
			return nil, err
		}
	case dtype.Float64:
		values := make([]float64, len(data)/8)
		for index := range values {
			values[index] = math.Float64frombits(binary.LittleEndian.Uint64(data[index*8:]))
		}
		if err := tensor.Write(result, values); err != nil {
			result.Close()
			return nil, err
		}
	default:
		result.Close()
		return nil, fmt.Errorf("%w: dtype %s", errs.ErrUnsupportedDType, elementType)
	}
	return result, nil
}

func decodeFloatBytes(elementType dtype.DType, data []byte) ([]float64, error) {
	switch elementType {
	case dtype.Float32:
		values := make([]float64, len(data)/4)
		for index := range values {
			values[index] = float64(math.Float32frombits(binary.LittleEndian.Uint32(data[index*4:])))
		}
		return values, nil
	case dtype.Float64:
		values := make([]float64, len(data)/8)
		for index := range values {
			values[index] = math.Float64frombits(binary.LittleEndian.Uint64(data[index*8:]))
		}
		return values, nil
	default:
		return nil, fmt.Errorf("%w: dtype %s", errs.ErrUnsupportedDType, elementType)
	}
}

func scaleFloatBytes(data []byte, elementType dtype.DType, factor float64) {
	if factor == 1 {
		return
	}
	switch elementType {
	case dtype.Float32:
		for offset := 0; offset+4 <= len(data); offset += 4 {
			bits := binary.LittleEndian.Uint32(data[offset:])
			binary.LittleEndian.PutUint32(data[offset:], math.Float32bits(math.Float32frombits(bits)*float32(factor)))
		}
	case dtype.Float64:
		for offset := 0; offset+8 <= len(data); offset += 8 {
			bits := binary.LittleEndian.Uint64(data[offset:])
			binary.LittleEndian.PutUint64(data[offset:], math.Float64bits(math.Float64frombits(bits)*factor))
		}
	}
}
