package interop

import (
	"encoding/binary"
	"fmt"
	"math"
	"strings"

	"github.com/adhitiad/gotorch/src/dtype"
	"github.com/adhitiad/gotorch/src/errs"
	"github.com/adhitiad/gotorch/src/tensor"
)

func parseTensorProto(r *pbReader, model *ONNXModel) error {
	name := ""
	var dataType uint64
	dims := make([]int64, 0)
	rawData := []byte(nil)
	floatData := []float32(nil)
	int32Data := []int32(nil)
	int64Data := []int64(nil)
	doubleData := []float64(nil)
	uint64Data := []uint64(nil)
	var typedCount int
	externalEntries := make(map[string]string)
	externalEntryCount := 0
	var dataLocation int64
	var externalOffsetField int64
	for r.pos < len(r.data) {
		field, wire, err := r.tag()
		if err != nil {
			return err
		}
		switch field {
		case 1: // dims
			var value uint64
			value, err = readSingleVarint(r, wire, "initializer dimension")
			if err == nil {
				if len(dims) >= r.limits.MaxDims {
					err = resourceCountLimit("onnx_dims", len(dims)+1, r.limits.MaxDims)
				} else if value > uint64(maxNativeInt64) {
					err = fmt.Errorf("%w: initializer dimension overflows", errs.ErrInvalidSerialization)
				} else {
					dims = append(dims, int64(value))
				}
			}
		case 2: // data_type
			dataType, err = readSingleVarint(r, wire, "initializer data_type")
		case 4: // name
			name, err = readStringField(r, wire, r.limits.MaxStringBytes, "initializer name")
		case 5: // raw_data
			rawData, err = readRawField(r, wire, r.limits.MaxMessageBytes, "initializer raw_data")
		case 6: // float_data
			var values []float32
			values, err = readPackedFloat32s(r, wire, &typedCount, r.limits.MaxElements)
			floatData = append(floatData, values...)
		case 7: // int32_data
			var values []int64
			values, err = readPackedVarints(r, wire, &typedCount, r.limits.MaxElements)
			if err == nil {
				for _, value := range values {
					if value < math.MinInt32 || value > math.MaxInt32 {
						return fmt.Errorf("%w: int32_data value %d is out of range", errs.ErrInvalidSerialization, value)
					}
					int32Data = append(int32Data, int32(value))
				}
			}
		case 8: // string_data
			if wire == pbWireBytes {
				_, err = r.rawBytes(r.limits.MaxStringBytes, "initializer string_data")
			}
			if err == nil {
				err = fmt.Errorf("%w: ONNX string initializer %q", errs.ErrUnsupportedDType, name)
			}
		case 9: // int64_data
			var values []int64
			values, err = readPackedVarints(r, wire, &typedCount, r.limits.MaxElements)
			int64Data = append(int64Data, values...)
		case 11: // double_data
			var values []float64
			values, err = readPackedFloat64s(r, wire, &typedCount, r.limits.MaxElements)
			doubleData = append(doubleData, values...)
		case 12: // uint64_data
			var values []uint64
			values, err = readPackedUint64s(r, wire, &typedCount, r.limits.MaxElements)
			uint64Data = append(uint64Data, values...)
		case 13: // external_data (StringStringEntryProto)
			externalEntryCount++
			if externalEntryCount > 64 {
				err = resourceCountLimit("onnx_external_entries", externalEntryCount, 64)
				break
			}
			err = r.subMessage("external_data entry", func(nested *pbReader) error {
				key, value, entryErr := parseStringStringEntry(nested)
				if entryErr != nil {
					return entryErr
				}
				if _, duplicate := externalEntries[key]; duplicate {
					return fmt.Errorf("%w: duplicate external_data key %q", errs.ErrInvalidSerialization, key)
				}
				externalEntries[key] = value
				return nil
			})
		case 14: // data_location (0=DEFAULT, 1=EXTERNAL)
			var value uint64
			value, err = readSingleVarint(r, wire, "data_location")
			if err == nil {
				if value > 1 {
					err = fmt.Errorf("%w: ONNX data_location %d is invalid", errs.ErrInvalidSerialization, value)
				} else {
					dataLocation = int64(value)
				}
			}
		case 15: // offset (external file offset, bila dinyatakan sebagai field)
			var value uint64
			value, err = readSingleVarint(r, wire, "external offset")
			if err == nil {
				if value > uint64(maxNativeInt64) {
					err = fmt.Errorf("%w: external offset overflows", errs.ErrInvalidSerialization)
				} else {
					externalOffsetField = int64(value)
				}
			}
		default:
			err = r.skip(wire)
		}
		if err != nil {
			return err
		}
	}
	if err := validateONNXName(name, r.limits.MaxStringBytes, "initializer name", false); err != nil {
		return err
	}
	if _, duplicate := model.initializers[name]; duplicate {
		return fmt.Errorf("%w: duplicate initializer %q", errs.ErrInvalidSerialization, name)
	}
	valueType, err := onnxElemType(dataType)
	if err != nil {
		return err
	}
	expected, overflow := checkedTensorElements(dims, r.limits.MaxElements)
	if overflow {
		return &ResourceLimitError{Limit: "onnx_initializer_elements", Actual: -1, Allowed: r.limits.MaxElements}
	}
	elementSize, err := valueType.Size()
	if err != nil {
		return fmt.Errorf("%w: initializer dtype %s", errs.ErrUnsupportedDType, valueType)
	}
	expectedBytes := expected * elementSize
	if expectedBytes > r.limits.MaxFileBytes {
		return &ResourceLimitError{Limit: "onnx_initializer_bytes", Actual: expectedBytes, Allowed: r.limits.MaxFileBytes}
	}
	if len(rawData) > 0 {
		if int64(len(rawData)) != expectedBytes {
			return fmt.Errorf("%w: initializer %q raw_data is %d bytes, want %d", errs.ErrInvalidSerialization, name, len(rawData), expectedBytes)
		}
		if typedCount != 0 {
			return fmt.Errorf("%w: initializer %q mixes raw_data and typed data", errs.ErrInvalidSerialization, name)
		}
	}
	isExternal := dataLocation == 1 || len(externalEntries) > 0
	if isExternal {
		if len(rawData) > 0 || typedCount > 0 {
			return fmt.Errorf("%w: initializer %q mixes external data with inline data", errs.ErrInvalidSerialization, name)
		}
		if !r.limits.AllowExternalData {
			return fmt.Errorf("%w: initializer %q uses external data; set AllowExternalData in ONNXLimits to load it", errs.ErrUnsupportedOperation, name)
		}
		if model.externalBaseDir == "" {
			return fmt.Errorf("%w: initializer %q uses external data but no base directory is configured; use ParseONNXWithBaseDir or ImportONNX", errs.ErrUnsupportedOperation, name)
		}
		for key := range externalEntries {
			switch key {
			case "basepath":
				// Lokasi selalu diselesaikan terhadap direktori model;
				// basepath yang mengalihkan resolusi tidak didukung dan
				// tidak boleh diabaikan diam-diam.
				if v := strings.TrimSpace(externalEntries[key]); v != "" && v != "." {
					return fmt.Errorf("%w: initializer %q external_data basepath %q is not supported; locations resolve against the model directory", errs.ErrUnsupportedOperation, name, externalEntries[key])
				}
			case "location", "offset", "length", "checksum":
			default:
				return fmt.Errorf("%w: initializer %q has unsupported external_data key %q", errs.ErrUnsupportedOperation, name, key)
			}
		}
		location, ok := externalEntries["location"]
		if !ok || location == "" {
			return fmt.Errorf("%w: initializer %q external_data requires a location", errs.ErrInvalidSerialization, name)
		}
		offset := externalOffsetField
		if rawOffset, present := externalEntries["offset"]; present {
			offset, err = parseExternalDecimal(rawOffset, "offset")
			if err != nil {
				return fmt.Errorf("initializer %q: %w", name, err)
			}
		}
		length := expectedBytes
		if rawLength, present := externalEntries["length"]; present {
			length, err = parseExternalDecimal(rawLength, "length")
			if err != nil {
				return fmt.Errorf("initializer %q: %w", name, err)
			}
			if length != expectedBytes {
				return fmt.Errorf("%w: initializer %q external length is %d bytes, want %d", errs.ErrInvalidSerialization, name, length, expectedBytes)
			}
		}
		if expectedBytes > r.limits.MaxExternalDataBytes {
			return &ResourceLimitError{Limit: "onnx_external_bytes", Actual: expectedBytes, Allowed: r.limits.MaxExternalDataBytes}
		}
		model.externalCount++
		if model.externalCount > r.limits.MaxExternalTensors {
			return &ResourceLimitError{Limit: "onnx_external_tensors", Actual: int64(model.externalCount), Allowed: int64(r.limits.MaxExternalTensors)}
		}
		model.externalBytes += expectedBytes
		if model.externalBytes > r.limits.MaxExternalDataBytes {
			return &ResourceLimitError{Limit: "onnx_external_bytes", Actual: model.externalBytes, Allowed: r.limits.MaxExternalDataBytes}
		}
		resolved, resolveErr := resolveONNXExternalPath(model.externalBaseDir, location)
		if resolveErr != nil {
			return fmt.Errorf("initializer %q: %w", name, resolveErr)
		}
		externalData, readErr := readONNXExternalBytes(resolved, offset, length)
		if readErr != nil {
			return fmt.Errorf("initializer %q: %w", name, readErr)
		}
		if checksumErr := verifyONNXExternalChecksum(externalEntries["checksum"], externalData); checksumErr != nil {
			return fmt.Errorf("initializer %q: %w", name, checksumErr)
		}
		rawData = externalData
	}
	created, err := buildONNXTensor(valueType, dims, rawData, floatData, int32Data, int64Data, doubleData, uint64Data, expected)
	if err != nil {
		return fmt.Errorf("initializer %q: %w", name, err)
	}
	model.initializers[name] = created
	model.shapes[name] = append([]int64(nil), dims...)
	model.types[name] = valueType
	return nil
}

func readRawField(r *pbReader, wire int, max int, label string) ([]byte, error) {
	if wire != pbWireBytes {
		return nil, fmt.Errorf("%w: %s must be length-delimited", errs.ErrInvalidSerialization, label)
	}
	return r.rawBytes(max, label)
}

func checkedTensorElements(dims []int64, max int64) (int64, bool) {
	elements := int64(1)
	for _, dim := range dims {
		if dim < 0 || dim > max {
			return 0, true
		}
		if dim == 0 {
			return 0, false
		}
		if elements > max/dim {
			return 0, true
		}
		elements *= dim
	}
	return elements, false
}

func buildONNXTensor(valueType dtype.DType, dims []int64, raw []byte, floats []float32, int32s []int32, int64s []int64, doubles []float64, uint64s []uint64, expected int64) (*tensor.Tensor, error) {
	if len(raw) > 0 {
		return tensorFromONNXRaw(valueType, dims, raw)
	}
	if int64(len(floats)) != expected && int64(len(int32s)) != expected && int64(len(int64s)) != expected && int64(len(doubles)) != expected && int64(len(uint64s)) != expected {
		return nil, fmt.Errorf("%w: initializer has no typed data for %d elements", errs.ErrInvalidSerialization, expected)
	}
	switch valueType {
	case dtype.Bool:
		values := make([]bool, len(int32s))
		for i, value := range int32s {
			values[i] = value != 0
		}
		return tensor.From(values, dims...)
	case dtype.Int8:
		values := make([]int8, len(int32s))
		for i, value := range int32s {
			if value < math.MinInt8 || value > math.MaxInt8 {
				return nil, fmt.Errorf("%w: int8 value %d is out of range", errs.ErrInvalidSerialization, value)
			}
			values[i] = int8(value)
		}
		return tensor.From(values, dims...)
	case dtype.Int16:
		values := make([]int16, len(int32s))
		for i, value := range int32s {
			if value < math.MinInt16 || value > math.MaxInt16 {
				return nil, fmt.Errorf("%w: int16 value %d is out of range", errs.ErrInvalidSerialization, value)
			}
			values[i] = int16(value)
		}
		return tensor.From(values, dims...)
	case dtype.Int32:
		return tensor.From(int32s, dims...)
	case dtype.Int64:
		return tensor.From(int64s, dims...)
	case dtype.Uint8:
		values := make([]uint8, len(int32s))
		for i, value := range int32s {
			if value < 0 || value > math.MaxUint8 {
				return nil, fmt.Errorf("%w: uint8 value %d is out of range", errs.ErrInvalidSerialization, value)
			}
			values[i] = uint8(value)
		}
		return tensor.From(values, dims...)
	case dtype.Uint16:
		values := make([]uint16, len(int32s))
		for i, value := range int32s {
			if value < 0 || value > math.MaxUint16 {
				return nil, fmt.Errorf("%w: uint16 value %d is out of range", errs.ErrInvalidSerialization, value)
			}
			values[i] = uint16(value)
		}
		return tensor.From(values, dims...)
	case dtype.Uint32:
		values := make([]uint32, len(int32s))
		for i, value := range int32s {
			if int64(value) < math.MinInt32 || int64(value) > math.MaxUint32 {
				return nil, fmt.Errorf("%w: uint32 value %d is out of range", errs.ErrInvalidSerialization, value)
			}
			values[i] = uint32(value)
		}
		return tensor.From(values, dims...)
	case dtype.Uint64:
		return tensor.From(uint64s, dims...)
	case dtype.Float32:
		return tensor.From(floats, dims...)
	case dtype.Float64:
		return tensor.From(doubles, dims...)
	case dtype.Float16, dtype.BFloat16:
		return nil, fmt.Errorf("%w: %s initializer must use raw_data", errs.ErrUnsupportedDType, valueType)
	default:
		return nil, fmt.Errorf("%w: initializer dtype %s", errs.ErrUnsupportedDType, valueType)
	}
}

func tensorFromONNXRaw(valueType dtype.DType, dims []int64, raw []byte) (*tensor.Tensor, error) {
	switch valueType {
	case dtype.Bool:
		for i, value := range raw {
			if value > 1 {
				return nil, fmt.Errorf("%w: ONNX bool raw_data byte %d is not 0 or 1", errs.ErrInvalidSerialization, i)
			}
		}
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
		return nil, fmt.Errorf("%w: initializer dtype %s", errs.ErrUnsupportedDType, valueType)
	}
}

func float32FromLE(data []byte) float32 {
	return math.Float32frombits(binary.LittleEndian.Uint32(data))
}
