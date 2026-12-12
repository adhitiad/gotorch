package interop

import (
	"encoding/hex"
	"fmt"
	"math"
	"strconv"
	"strings"

	"github.com/adhitiad/gotorch/src/dtype"
	"github.com/adhitiad/gotorch/src/errs"
	"github.com/adhitiad/gotorch/src/tensor"
)

func parseShFloat(s string, elem string) (float64, error) {
	if strings.HasPrefix(s, "0x") || strings.HasPrefix(s, "0X") {
		bits, err := strconv.ParseUint(s[2:], 16, 64)
		if err != nil {
			return 0, err
		}
		if elem == "f32" {
			return float64(math.Float32frombits(uint32(bits))), nil
		}
		return math.Float64frombits(bits), nil
	}
	v, err := strconv.ParseFloat(s, 64)
	if err != nil {
		return 0, err
	}
	if elem == "f32" {
		return float64(float32(v)), nil
	}
	return v, nil
}

func parseShInt(s string) (int64, error) {
	if strings.HasPrefix(s, "0x") || strings.HasPrefix(s, "0X") {
		v, err := strconv.ParseUint(s[2:], 16, 64)
		if err != nil {
			return 0, err
		}
		return int64(v), nil
	}
	return strconv.ParseInt(s, 10, 64)
}

func float32ToHalfBits(f float32) uint16 {
	bits := math.Float32bits(f)
	sign := uint16(bits>>16) & 0x8000
	exp := int32((bits>>23)&0xff) - 112
	frac := bits & 0x7fffff
	if exp >= 31 {
		return sign | 0x7c00
	}
	if exp <= 0 {
		// Subnormal / nol: geser fraksi mantissa.
		if exp < -10 {
			return sign
		}
		frac |= 0x800000
		shift := uint(14 - exp)
		return sign | uint16(frac>>shift)
	}
	return sign | uint16(exp<<10) | uint16(frac>>13)
}

// buildShConstantTensor membangun tensor konstanta dari dense MLIR
// sesuai tipe tensor target, dengan validasi jumlah elemen dan batas.
func buildShConstantTensor(typ shType, nums []string, hexText string, isHex bool, limits ONNXLimits) (*tensor.Tensor, error) {
	if typ.Dynamic {
		return nil, fmt.Errorf("%w: StableHLO constant has a dynamic tensor shape", errs.ErrUnsupportedOperation)
	}
	dt, err := typ.dtype()
	if err != nil {
		return nil, err
	}
	elemSize, err := shElemSize(typ.Elem)
	if err != nil {
		return nil, err
	}
	numel, overflow := checkedTensorElements(typ.Dims, limits.MaxElements)
	if overflow {
		return nil, &ResourceLimitError{Limit: "stablehlo_elements", Actual: -1, Allowed: limits.MaxElements}
	}
	if isHex {
		var content []byte
		if strings.HasPrefix(hexText, "0x") || strings.HasPrefix(hexText, "0X") {
			decoded, derr := hex.DecodeString(strings.TrimPrefix(strings.TrimPrefix(hexText, "0x"), "0X"))
			if derr != nil {
				return nil, fmt.Errorf("%w: StableHLO dense hex string is malformed: %v", errs.ErrInvalidSerialization, derr)
			}
			content = decoded
		} else {
			content = []byte(hexText)
		}
		if int64(len(content)) != numel*elemSize {
			return nil, fmt.Errorf("%w: StableHLO dense hex has %d bytes, want %d for shape %v elem %s", errs.ErrInvalidSerialization, len(content), numel*elemSize, typ.Dims, typ.Elem)
		}
		return decodeTFRawContent(dt, typ.Dims, content)
	}
	if int64(len(nums)) != numel {
		return nil, fmt.Errorf("%w: StableHLO dense has %d elements, want %d for shape %v", errs.ErrInvalidSerialization, len(nums), numel, typ.Dims)
	}
	switch dt {
	case dtype.Float32:
		values := make([]float32, len(nums))
		for i, s := range nums {
			v, err := parseShFloat(s, "f32")
			if err != nil {
				return nil, fmt.Errorf("%w: StableHLO dense float element %q: %v", errs.ErrInvalidSerialization, s, err)
			}
			values[i] = float32(v)
		}
		return tensor.From(values, typ.Dims...)
	case dtype.Float64:
		values := make([]float64, len(nums))
		for i, s := range nums {
			v, err := parseShFloat(s, "f64")
			if err != nil {
				return nil, fmt.Errorf("%w: StableHLO dense float element %q: %v", errs.ErrInvalidSerialization, s, err)
			}
			values[i] = v
		}
		return tensor.From(values, typ.Dims...)
	case dtype.Float16:
		values := make([]tensor.Float16Bits, len(nums))
		for i, s := range nums {
			v, err := parseShFloat(s, "f32")
			if err != nil {
				return nil, fmt.Errorf("%w: StableHLO dense float16 element %q: %v", errs.ErrInvalidSerialization, s, err)
			}
			values[i] = tensor.Float16Bits(float32ToHalfBits(float32(v)))
		}
		return tensor.From(values, typ.Dims...)
	case dtype.BFloat16:
		values := make([]tensor.BFloat16Bits, len(nums))
		for i, s := range nums {
			v, err := parseShFloat(s, "f32")
			if err != nil {
				return nil, fmt.Errorf("%w: StableHLO dense bfloat16 element %q: %v", errs.ErrInvalidSerialization, s, err)
			}
			values[i] = tensor.BFloat16Bits(uint16(math.Float32bits(float32(v)) >> 16))
		}
		return tensor.From(values, typ.Dims...)
	case dtype.Bool:
		values := make([]bool, len(nums))
		for i, s := range nums {
			values[i] = s == "true" || s == "1"
		}
		return tensor.From(values, typ.Dims...)
	case dtype.Int8:
		values := make([]int8, len(nums))
		for i, s := range nums {
			v, err := parseShInt(s)
			if err != nil {
				return nil, fmt.Errorf("%w: StableHLO dense int element %q: %v", errs.ErrInvalidSerialization, s, err)
			}
			values[i] = int8(v)
		}
		return tensor.From(values, typ.Dims...)
	case dtype.Uint8:
		values := make([]uint8, len(nums))
		for i, s := range nums {
			v, err := parseShInt(s)
			if err != nil {
				return nil, fmt.Errorf("%w: StableHLO dense int element %q: %v", errs.ErrInvalidSerialization, s, err)
			}
			values[i] = uint8(v)
		}
		return tensor.From(values, typ.Dims...)
	case dtype.Int16:
		values := make([]int16, len(nums))
		for i, s := range nums {
			v, err := parseShInt(s)
			if err != nil {
				return nil, fmt.Errorf("%w: StableHLO dense int element %q: %v", errs.ErrInvalidSerialization, s, err)
			}
			values[i] = int16(v)
		}
		return tensor.From(values, typ.Dims...)
	case dtype.Uint16:
		values := make([]uint16, len(nums))
		for i, s := range nums {
			v, err := parseShInt(s)
			if err != nil {
				return nil, fmt.Errorf("%w: StableHLO dense int element %q: %v", errs.ErrInvalidSerialization, s, err)
			}
			values[i] = uint16(v)
		}
		return tensor.From(values, typ.Dims...)
	case dtype.Int32:
		values := make([]int32, len(nums))
		for i, s := range nums {
			v, err := parseShInt(s)
			if err != nil {
				return nil, fmt.Errorf("%w: StableHLO dense int element %q: %v", errs.ErrInvalidSerialization, s, err)
			}
			values[i] = int32(v)
		}
		return tensor.From(values, typ.Dims...)
	case dtype.Uint32:
		values := make([]uint32, len(nums))
		for i, s := range nums {
			v, err := parseShInt(s)
			if err != nil {
				return nil, fmt.Errorf("%w: StableHLO dense int element %q: %v", errs.ErrInvalidSerialization, s, err)
			}
			values[i] = uint32(v)
		}
		return tensor.From(values, typ.Dims...)
	case dtype.Int64:
		values := make([]int64, len(nums))
		for i, s := range nums {
			v, err := parseShInt(s)
			if err != nil {
				return nil, fmt.Errorf("%w: StableHLO dense int element %q: %v", errs.ErrInvalidSerialization, s, err)
			}
			values[i] = v
		}
		return tensor.From(values, typ.Dims...)
	case dtype.Uint64:
		values := make([]uint64, len(nums))
		for i, s := range nums {
			v, err := parseShInt(s)
			if err != nil {
				return nil, fmt.Errorf("%w: StableHLO dense int element %q: %v", errs.ErrInvalidSerialization, s, err)
			}
			values[i] = uint64(v)
		}
		return tensor.From(values, typ.Dims...)
	default:
		return nil, fmt.Errorf("%w: StableHLO dense element type %s", errs.ErrUnsupportedDType, dt)
	}
}
