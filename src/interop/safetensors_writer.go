package interop

import (
	"encoding/binary"
	"encoding/json"
	"fmt"
	"math"
	"os"
	"path/filepath"
	"sort"

	"github.com/adhitiad/gotorch/src/dtype"
	"github.com/adhitiad/gotorch/src/errs"
	"github.com/adhitiad/gotorch/src/tensor"
)

// SafetensorsWriteEntry memasangkan nama dengan tensor yang akan ditulis.
type SafetensorsWriteEntry struct {
	Name   string         `json:"name"`
	Tensor *tensor.Tensor `json:"-"`
}

// MarshalSafetensors menyusun file Safetensors lengkap di memori.
func MarshalSafetensors(entries []SafetensorsWriteEntry, metadata map[string]string, limits SafetensorsLimits) ([]byte, error) {
	if err := limits.Validate(); err != nil {
		return nil, err
	}
	if len(entries) > limits.MaxTensors {
		return nil, &ResourceLimitError{
			Limit: "safetensors_tensor_count", Actual: int64(len(entries)), Allowed: int64(limits.MaxTensors),
		}
	}
	ordered := append([]SafetensorsWriteEntry(nil), entries...)
	sort.Slice(ordered, func(i, j int) bool { return ordered[i].Name < ordered[j].Name })

	header := make(map[string]any, len(ordered)+1)
	data := make([]byte, 0)
	names := make(map[string]struct{}, len(ordered))
	cursor := int64(0)
	for _, entry := range ordered {
		if err := validateSafetensorsString(entry.Name, limits.MaxStringBytes); err != nil {
			return nil, err
		}
		if err := validateSafetensorsName(entry.Name); err != nil {
			return nil, err
		}
		if _, duplicate := names[entry.Name]; duplicate {
			return nil, fmt.Errorf("%w: duplicate safetensors tensor %q", errs.ErrInvalidArgument, entry.Name)
		}
		names[entry.Name] = struct{}{}
		if entry.Tensor == nil {
			return nil, fmt.Errorf("%w: safetensors tensor %q has no value", errs.ErrInvalidArgument, entry.Name)
		}
		meta, err := entry.Tensor.Metadata()
		if err != nil {
			return nil, fmt.Errorf("safetensors tensor %q metadata: %w", entry.Name, err)
		}
		if meta.Shape().Rank() > limits.MaxShapeRank {
			return nil, &ResourceLimitError{
				Limit: "safetensors_shape_rank", Actual: int64(meta.Shape().Rank()), Allowed: int64(limits.MaxShapeRank),
			}
		}
		for _, dim := range meta.Shape().Dims() {
			if dim > limits.MaxDimension {
				return nil, &ResourceLimitError{
					Limit: "safetensors_dimension", Actual: dim, Allowed: limits.MaxDimension,
				}
			}
		}
		elements, err := meta.Numel()
		if err != nil {
			return nil, err
		}
		if elements > limits.MaxElements {
			return nil, &ResourceLimitError{
				Limit: "safetensors_elements", Actual: elements, Allowed: limits.MaxElements,
			}
		}
		token, ok := safetensorsToken(meta.DType())
		if !ok {
			return nil, fmt.Errorf("%w: safetensors output dtype %s", errs.ErrUnsupportedDType, meta.DType())
		}
		raw, err := encodeSafetensorsTensor(entry.Tensor, meta.DType())
		if err != nil {
			return nil, fmt.Errorf("encode safetensors tensor %q: %w", entry.Name, err)
		}
		want, err := checkedSafetensorsBytes(elements, meta.DType())
		if err != nil {
			return nil, err
		}
		if int64(len(raw)) != want {
			return nil, fmt.Errorf("%w: encoded %d bytes for %s, want %d", errs.ErrInvalidState, len(raw), meta.DType(), want)
		}
		if int64(len(data))+int64(len(raw)) > limits.MaxFileBytes {
			return nil, &ResourceLimitError{
				Limit: "safetensors_data_bytes", Actual: int64(len(data)) + int64(len(raw)), Allowed: limits.MaxFileBytes,
			}
		}
		end := cursor + int64(len(raw))
		header[entry.Name] = safetensorsHeaderEntry{
			DType:       token,
			Shape:       meta.Shape().Dims(),
			DataOffsets: []int64{cursor, end},
		}
		data = append(data, raw...)
		cursor = end
	}

	if len(metadata) > 0 {
		validated := make(map[string]string, len(metadata))
		var metadataBytes int64
		for key, value := range metadata {
			if err := validateSafetensorsName(key); err != nil {
				return nil, fmt.Errorf("safetensors metadata key: %w", err)
			}
			if err := validateSafetensorsString(value, limits.MaxStringBytes); err != nil {
				return nil, fmt.Errorf("safetensors metadata value %q: %w", key, err)
			}
			next, err := checkedArtifactAdd(metadataBytes, int64(len(key)+len(value)))
			if err != nil {
				return nil, err
			}
			metadataBytes = next
			if metadataBytes > limits.MaxMetadataBytes {
				return nil, &ResourceLimitError{
					Limit: "safetensors_metadata_bytes", Actual: metadataBytes, Allowed: limits.MaxMetadataBytes,
				}
			}
			validated[key] = value
		}
		if len(validated) > limits.MaxTensors {
			return nil, &ResourceLimitError{
				Limit: "safetensors_metadata_count", Actual: int64(len(validated)), Allowed: int64(limits.MaxTensors),
			}
		}
		header[safetensorsMetadataKey] = validated
	}

	headerBytes, err := json.Marshal(header)
	if err != nil {
		return nil, fmt.Errorf("marshal safetensors header: %w", err)
	}
	if int64(len(headerBytes)) > limits.MaxHeaderBytes {
		return nil, &ResourceLimitError{
			Limit: "safetensors_header_bytes", Actual: int64(len(headerBytes)), Allowed: limits.MaxHeaderBytes,
		}
	}
	total := int64(safetensorsHeaderPrefixBytes) + int64(len(headerBytes)) + int64(len(data))
	if total > limits.MaxFileBytes {
		return nil, &ResourceLimitError{
			Limit: "safetensors_file_bytes", Actual: total, Allowed: limits.MaxFileBytes,
		}
	}

	result := make([]byte, 0, total)
	var prefix [safetensorsHeaderPrefixBytes]byte
	binary.LittleEndian.PutUint64(prefix[:], uint64(len(headerBytes)))
	result = append(result, prefix[:]...)
	result = append(result, headerBytes...)
	result = append(result, data...)
	return result, nil
}

// WriteSafetensorsFile menulis file secara atomik.
func WriteSafetensorsFile(path string, entries []SafetensorsWriteEntry, metadata map[string]string, limits SafetensorsLimits) error {
	data, err := MarshalSafetensors(entries, metadata, limits)
	if err != nil {
		return err
	}
	dir := filepath.Dir(path)
	if err := os.MkdirAll(dir, 0o755); err != nil {
		return fmt.Errorf("create safetensors dir: %w", err)
	}
	tmpPath := path + ".tmp"
	if err := os.WriteFile(tmpPath, data, 0o644); err != nil {
		return fmt.Errorf("write safetensors tmp: %w", err)
	}
	if err := os.Rename(tmpPath, path); err != nil {
		return fmt.Errorf("rename safetensors file: %w", err)
	}
	return nil
}

func encodeSafetensorsTensor(value *tensor.Tensor, elementType dtype.DType) ([]byte, error) {
	switch elementType {
	case dtype.Bool:
		values, err := tensor.Read[bool](value)
		if err != nil {
			return nil, err
		}
		return encodeBoolValues(values), nil
	case dtype.Int8:
		values, err := tensor.Read[int8](value)
		if err != nil {
			return nil, err
		}
		return append([]byte(nil), asUnsignedInt8(values)...), nil
	case dtype.Uint8:
		values, err := tensor.Read[uint8](value)
		if err != nil {
			return nil, err
		}
		return append([]byte(nil), values...), nil
	case dtype.Int16:
		values, err := tensor.Read[int16](value)
		if err != nil {
			return nil, err
		}
		return encodeInt16Values(values), nil
	case dtype.Uint16:
		values, err := tensor.Read[uint16](value)
		if err != nil {
			return nil, err
		}
		return encodeUint16Values(values), nil
	case dtype.Int32:
		values, err := tensor.Read[int32](value)
		if err != nil {
			return nil, err
		}
		return encodeInt32Values(values), nil
	case dtype.Uint32:
		values, err := tensor.Read[uint32](value)
		if err != nil {
			return nil, err
		}
		return encodeUint32Values(values), nil
	case dtype.Int64:
		values, err := tensor.Read[int64](value)
		if err != nil {
			return nil, err
		}
		return encodeInt64Values(values), nil
	case dtype.Uint64:
		values, err := tensor.Read[uint64](value)
		if err != nil {
			return nil, err
		}
		return encodeUint64Values(values), nil
	case dtype.Float16:
		values, err := tensor.Read[tensor.Float16Bits](value)
		if err != nil {
			return nil, err
		}
		return encodeUint16Values(asUint16Slice(values)), nil
	case dtype.BFloat16:
		values, err := tensor.Read[tensor.BFloat16Bits](value)
		if err != nil {
			return nil, err
		}
		return encodeUint16Values(asUint16SliceBFloat(values)), nil
	case dtype.Float32:
		values, err := tensor.Read[float32](value)
		if err != nil {
			return nil, err
		}
		return encodeFloat32Values(values), nil
	case dtype.Float64:
		values, err := tensor.Read[float64](value)
		if err != nil {
			return nil, err
		}
		return encodeFloat64Values(values), nil
	default:
		return nil, fmt.Errorf("%w: safetensors output dtype %s", errs.ErrUnsupportedDType, elementType)
	}
}

func asUnsignedInt8(values []int8) []byte {
	result := make([]byte, len(values))
	for i := range values {
		result[i] = byte(values[i])
	}
	return result
}

func asUint16Slice(values []tensor.Float16Bits) []uint16 {
	result := make([]uint16, len(values))
	for i := range values {
		result[i] = uint16(values[i])
	}
	return result
}

func asUint16SliceBFloat(values []tensor.BFloat16Bits) []uint16 {
	result := make([]uint16, len(values))
	for i := range values {
		result[i] = uint16(values[i])
	}
	return result
}

func encodeBoolValues(values []bool) []byte {
	result := make([]byte, len(values))
	for i, value := range values {
		if value {
			result[i] = 1
		}
	}
	return result
}

func encodeInt16Values(values []int16) []byte {
	result := make([]byte, len(values)*2)
	for i, value := range values {
		binary.LittleEndian.PutUint16(result[i*2:], uint16(value))
	}
	return result
}

func encodeUint16Values(values []uint16) []byte {
	result := make([]byte, len(values)*2)
	for i, value := range values {
		binary.LittleEndian.PutUint16(result[i*2:], value)
	}
	return result
}

func encodeInt32Values(values []int32) []byte {
	result := make([]byte, len(values)*4)
	for i, value := range values {
		binary.LittleEndian.PutUint32(result[i*4:], uint32(value))
	}
	return result
}

func encodeUint32Values(values []uint32) []byte {
	result := make([]byte, len(values)*4)
	for i, value := range values {
		binary.LittleEndian.PutUint32(result[i*4:], value)
	}
	return result
}

func encodeInt64Values(values []int64) []byte {
	result := make([]byte, len(values)*8)
	for i, value := range values {
		binary.LittleEndian.PutUint64(result[i*8:], uint64(value))
	}
	return result
}

func encodeUint64Values(values []uint64) []byte {
	result := make([]byte, len(values)*8)
	for i, value := range values {
		binary.LittleEndian.PutUint64(result[i*8:], value)
	}
	return result
}

func encodeFloat32Values(values []float32) []byte {
	result := make([]byte, len(values)*4)
	for i, value := range values {
		binary.LittleEndian.PutUint32(result[i*4:], math.Float32bits(value))
	}
	return result
}

func encodeFloat64Values(values []float64) []byte {
	result := make([]byte, len(values)*8)
	for i, value := range values {
		binary.LittleEndian.PutUint64(result[i*8:], math.Float64bits(value))
	}
	return result
}
