package interop

import (
	"fmt"

	"github.com/adhitiad/gotorch/src/dtype"
	"github.com/adhitiad/gotorch/src/errs"
)

func registerValueInfo(model *ONNXModel, info ONNXValueInfo) {
	model.shapes[info.Name] = append([]int64(nil), info.Shape...)
	model.types[info.Name] = info.DType
}

func parseValueInfoProto(r *pbReader, limits ONNXLimits) (ONNXValueInfo, error) {
	info := ONNXValueInfo{}
	for r.pos < len(r.data) {
		field, wire, err := r.tag()
		if err != nil {
			return ONNXValueInfo{}, err
		}
		switch field {
		case 1: // name
			info.Name, err = readStringField(r, wire, limits.MaxStringBytes, "value name")
		case 2: // type
			err = r.subMessage("value type", func(nested *pbReader) error {
				result, err := parseTypeProto(nested, limits)
				if err != nil {
					return err
				}
				info.DType = result.ElemType
				info.Shape = result.Shape
				info.ShapeKnown = result.Known
				return nil
			})
		default:
			err = r.skip(wire)
		}
		if err != nil {
			return ONNXValueInfo{}, err
		}
	}
	if err := validateONNXName(info.Name, limits.MaxStringBytes, "value name", false); err != nil {
		return ONNXValueInfo{}, err
	}
	if info.DType == dtype.Invalid {
		return ONNXValueInfo{}, fmt.Errorf("%w: value %q has no tensor type", errs.ErrInvalidSerialization, info.Name)
	}
	return info, nil
}

func parseTypeProto(r *pbReader, limits ONNXLimits) (onnxTensorType, error) {
	var result onnxTensorType
	for r.pos < len(r.data) {
		field, wire, err := r.tag()
		if err != nil {
			return result, err
		}
		switch field {
		case 1: // tensor_type
			err = r.subMessage("tensor type", func(nested *pbReader) error {
				inner, err := parseTensorTypeProto(nested, limits)
				if err != nil {
					return err
				}
				result = inner
				return nil
			})
		default:
			err = r.skip(wire)
		}
		if err != nil {
			return result, err
		}
	}
	return result, nil
}

type onnxTensorType struct {
	ElemType dtype.DType
	Shape    []int64
	Known    bool
}

func parseTensorTypeProto(r *pbReader, limits ONNXLimits) (onnxTensorType, error) {
	var result onnxTensorType
	for r.pos < len(r.data) {
		field, wire, err := r.tag()
		if err != nil {
			return result, err
		}
		switch field {
		case 1: // elem_type
			var value uint64
			value, err = readSingleVarint(r, wire, "tensor elem_type")
			if err != nil {
				return result, err
			}
			result.ElemType, err = onnxElemType(value)
		case 2: // shape
			err = r.subMessage("tensor shape", func(nested *pbReader) error {
				result.Shape, result.Known, err = parseTensorShapeProto(nested, limits)
				return err
			})
		default:
			err = r.skip(wire)
		}
		if err != nil {
			return result, err
		}
	}
	if result.ElemType == dtype.Invalid {
		return result, fmt.Errorf("%w: ONNX tensor type has no elem_type", errs.ErrInvalidSerialization)
	}
	return result, nil
}

func parseTensorShapeProto(r *pbReader, limits ONNXLimits) ([]int64, bool, error) {
	shape := make([]int64, 0)
	known := true
	for r.pos < len(r.data) {
		field, wire, err := r.tag()
		if err != nil {
			return nil, false, err
		}
		if field != 1 {
			if err := r.skip(wire); err != nil {
				return nil, false, err
			}
			continue
		}
		if len(shape) >= limits.MaxDims {
			return nil, false, resourceCountLimit("onnx_dims", len(shape)+1, limits.MaxDims)
		}
		err = r.subMessage("dimension", func(nested *pbReader) error {
			dim, err := parseDimension(nested)
			if err != nil {
				return err
			}
			if dim == onnxUnknownDim {
				known = false
			}
			shape = append(shape, dim)
			return nil
		})
		if err != nil {
			return nil, false, err
		}
	}
	return shape, known, nil
}

const onnxUnknownDim = -1

func parseDimension(r *pbReader) (int64, error) {
	var dim int64
	for r.pos < len(r.data) {
		field, wire, err := r.tag()
		if err != nil {
			return 0, err
		}
		switch field {
		case 1: // dim_value
			var value uint64
			value, err = readSingleVarint(r, wire, "dim_value")
			if err != nil {
				return 0, err
			}
			if value > uint64(maxNativeInt64) {
				return 0, fmt.Errorf("%w: dim_value overflows", errs.ErrInvalidSerialization)
			}
			dim = int64(value)
		case 2: // dim_param
			_, err = readStringField(r, wire, 4096, "dim_param")
			dim = onnxUnknownDim
		default:
			err = r.skip(wire)
		}
		if err != nil {
			return 0, err
		}
	}
	if dim < onnxUnknownDim {
		return 0, fmt.Errorf("%w: negative ONNX dimension", errs.ErrInvalidSerialization)
	}
	return dim, nil
}

func onnxElemType(value uint64) (dtype.DType, error) {
	switch value {
	case 1:
		return dtype.Float32, nil
	case 2:
		return dtype.Uint8, nil
	case 3:
		return dtype.Int8, nil
	case 4:
		return dtype.Uint16, nil
	case 5:
		return dtype.Int16, nil
	case 6:
		return dtype.Int32, nil
	case 7:
		return dtype.Int64, nil
	case 9:
		return dtype.Bool, nil
	case 10:
		return dtype.Float16, nil
	case 16:
		return dtype.BFloat16, nil
	case 17, 19:
		// FLOAT8E4M3FN (17) / FLOAT8E5M2 (19): disimpan sebagai byte
		// uint8 mentah; semantik format hidup di quantization.FP8Format,
		// tidak ada dtype FP8 generik. Varian lain (mis. 18 FNUZ,
		// 20 E8M0) tetap ditolak.
		return dtype.Uint8, nil
	case 11:
		return dtype.Float64, nil
	case 12:
		return dtype.Uint32, nil
	case 13:
		return dtype.Uint64, nil
	default:
		return dtype.Invalid, fmt.Errorf("%w: ONNX elem_type %d", errs.ErrUnsupportedDType, value)
	}
}

func readStringField(r *pbReader, wire int, max int, label string) (string, error) {
	if wire != pbWireBytes {
		return "", fmt.Errorf("%w: %s must be a length-delimited field", errs.ErrInvalidSerialization, label)
	}
	raw, err := r.rawBytes(max, label)
	if err != nil {
		return "", err
	}
	return string(raw), nil
}

func validateONNXName(value string, max int, label string, allowEmpty bool) error {
	if err := validateNativeString(value, max, label, allowEmpty); err != nil {
		return err
	}
	for _, r := range value {
		if r == '\n' || r == '\r' || r == '\t' {
			return fmt.Errorf("%w: %s contains whitespace", errs.ErrInvalidArgument, label)
		}
	}
	return nil
}

func validateUniqueStrings(values []string, max int, label string, allowEmpty bool) error {
	seen := make(map[string]struct{}, len(values))
	for _, value := range values {
		if err := validateONNXName(value, max, label, allowEmpty); err != nil {
			return err
		}
		if _, duplicate := seen[value]; duplicate && !allowEmpty {
			return fmt.Errorf("%w: duplicate %s %q", errs.ErrInvalidSerialization, label, value)
		}
		seen[value] = struct{}{}
	}
	return nil
}
