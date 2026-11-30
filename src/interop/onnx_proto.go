package interop

import (
	"encoding/binary"
	"fmt"
	"math"

	"github.com/adhitiad/gotorch/src/errs"
)

const (
	pbWireVarint = 0
	pbWire64     = 1
	pbWireBytes  = 2
	pbWire32     = 5
)

type pbReader struct {
	data   []byte
	pos    int
	limits ONNXLimits
	depth  int
}

func newPBReader(data []byte, limits ONNXLimits, depth int) *pbReader {
	return &pbReader{data: data, limits: limits, depth: depth}
}

func (r *pbReader) done() error {
	if r == nil || r.pos != len(r.data) {
		return fmt.Errorf("%w: protobuf message has trailing bytes", errs.ErrInvalidSerialization)
	}
	return nil
}

func (r *pbReader) varint() (uint64, error) {
	if r == nil {
		return 0, errs.ErrInvalidArgument
	}
	var value uint64
	for i := 0; i < 10; i++ {
		if r.pos >= len(r.data) {
			return 0, fmt.Errorf("%w: truncated protobuf varint", errs.ErrInvalidSerialization)
		}
		current := r.data[r.pos]
		r.pos++
		if i == 9 && current > 1 {
			return 0, fmt.Errorf("%w: protobuf varint overflows", errs.ErrInvalidSerialization)
		}
		value |= uint64(current&0x7f) << (7 * i)
		if current&0x80 == 0 {
			return value, nil
		}
	}
	return 0, fmt.Errorf("%w: protobuf varint is too long", errs.ErrInvalidSerialization)
}

func (r *pbReader) tag() (int, int, error) {
	value, err := r.varint()
	if err != nil {
		return 0, 0, err
	}
	field := int(value >> 3)
	wire := int(value & 7)
	if field <= 0 || (wire != pbWireVarint && wire != pbWire64 && wire != pbWireBytes && wire != pbWire32) {
		return 0, 0, fmt.Errorf("%w: invalid protobuf tag", errs.ErrInvalidSerialization)
	}
	return field, wire, nil
}

func (r *pbReader) rawBytes(max int, label string) ([]byte, error) {
	if r == nil {
		return nil, errs.ErrInvalidArgument
	}
	length, err := r.varint()
	if err != nil {
		return nil, err
	}
	if length > uint64(max) {
		return nil, &ResourceLimitError{
			Limit: "onnx_field_bytes", Actual: int64(length), Allowed: int64(max),
		}
	}
	if length > uint64(len(r.data)-r.pos) {
		return nil, fmt.Errorf("%w: truncated %s", errs.ErrInvalidSerialization, label)
	}
	start := r.pos
	r.pos += int(length)
	return r.data[start:r.pos], nil
}

func (r *pbReader) subMessage(label string, fn func(*pbReader) error) error {
	if r == nil || fn == nil {
		return errs.ErrInvalidArgument
	}
	raw, err := r.rawBytes(r.limits.MaxMessageBytes, label)
	if err != nil {
		return err
	}
	if r.depth+1 > r.limits.MaxDepth {
		return &ResourceLimitError{
			Limit: "onnx_depth", Actual: int64(r.depth + 1), Allowed: int64(r.limits.MaxDepth),
		}
	}
	nested := newPBReader(raw, r.limits, r.depth+1)
	if err := fn(nested); err != nil {
		return err
	}
	return nested.done()
}

func (r *pbReader) skip(wire int) error {
	switch wire {
	case pbWireVarint:
		_, err := r.varint()
		return err
	case pbWire64:
		return r.skipFixed(8)
	case pbWireBytes:
		_, err := r.rawBytes(r.limits.MaxMessageBytes, "protobuf field")
		return err
	case pbWire32:
		return r.skipFixed(4)
	default:
		return fmt.Errorf("%w: unsupported protobuf wire type %d", errs.ErrInvalidSerialization, wire)
	}
}

func (r *pbReader) skipFixed(size int) error {
	if len(r.data)-r.pos < size {
		return fmt.Errorf("%w: truncated fixed protobuf field", errs.ErrInvalidSerialization)
	}
	r.pos += size
	return nil
}

func markSeen(seen *uint64, field int, label string) error {
	if field < 1 || field > 64 {
		return fmt.Errorf("%w: %s field number out of range", errs.ErrInvalidSerialization, label)
	}
	bit := uint64(1) << (field - 1)
	if *seen&bit != 0 {
		return fmt.Errorf("%w: duplicate %s field %d", errs.ErrInvalidSerialization, label, field)
	}
	*seen |= bit
	return nil
}

func readVarintInt64(r *pbReader, wire int, count *int, max int64) (int64, error) {
	if wire != pbWireVarint {
		return 0, fmt.Errorf("%w: expected varint protobuf field", errs.ErrInvalidSerialization)
	}
	if int64(*count) >= max {
		return 0, resourceCountLimit64("onnx_int_count", int64(*count+1), max)
	}
	*count++
	value, err := r.varint()
	return int64(value), err
}

func readPackedVarints(r *pbReader, wire int, count *int, max int64) ([]int64, error) {
	if wire == pbWireVarint {
		value, err := readVarintInt64(r, wire, count, max)
		if err != nil {
			return nil, err
		}
		return []int64{value}, nil
	}
	if wire != pbWireBytes {
		return nil, fmt.Errorf("%w: expected packed varint protobuf field", errs.ErrInvalidSerialization)
	}
	raw, err := r.rawBytes(r.limits.MaxMessageBytes, "packed integers")
	if err != nil {
		return nil, err
	}
	inner := newPBReader(raw, r.limits, r.depth)
	values := make([]int64, 0)
	for inner.pos < len(inner.data) {
		value, err := readVarintInt64(inner, pbWireVarint, count, max)
		if err != nil {
			return nil, err
		}
		values = append(values, value)
	}
	return values, nil
}

func readPackedFloat32s(r *pbReader, wire int, count *int, max int64) ([]float32, error) {
	if wire == pbWire32 {
		if int64(*count) >= max {
			return nil, resourceCountLimit64("onnx_float_count", int64(*count+1), max)
		}
		*count++
		if err := r.skipFixed(4); err != nil {
			return nil, err
		}
		start := r.pos - 4
		return []float32{math.Float32frombits(binary.LittleEndian.Uint32(r.data[start:]))}, nil
	}
	if wire != pbWireBytes {
		return nil, fmt.Errorf("%w: expected packed float32 protobuf field", errs.ErrInvalidSerialization)
	}
	raw, err := r.rawBytes(r.limits.MaxMessageBytes, "packed float32")
	if err != nil {
		return nil, err
	}
	if len(raw)%4 != 0 || int64(len(raw)/4) > max-int64(*count) {
		return nil, resourceCountLimit64("onnx_float_count", int64(*count+len(raw)/4+1), max)
	}
	values := make([]float32, len(raw)/4)
	for i := range values {
		values[i] = math.Float32frombits(binary.LittleEndian.Uint32(raw[i*4:]))
	}
	*count += len(values)
	return values, nil
}

func readPackedFloat64s(r *pbReader, wire int, count *int, max int64) ([]float64, error) {
	if wire == pbWire64 {
		if int64(*count) >= max {
			return nil, resourceCountLimit64("onnx_double_count", int64(*count+1), max)
		}
		*count++
		if err := r.skipFixed(8); err != nil {
			return nil, err
		}
		start := r.pos - 8
		return []float64{math.Float64frombits(binary.LittleEndian.Uint64(r.data[start:]))}, nil
	}
	if wire != pbWireBytes {
		return nil, fmt.Errorf("%w: expected packed float64 protobuf field", errs.ErrInvalidSerialization)
	}
	raw, err := r.rawBytes(r.limits.MaxMessageBytes, "packed float64")
	if err != nil {
		return nil, err
	}
	if len(raw)%8 != 0 || int64(len(raw)/8) > max-int64(*count) {
		return nil, resourceCountLimit64("onnx_double_count", int64(*count+len(raw)/8+1), max)
	}
	values := make([]float64, len(raw)/8)
	for i := range values {
		values[i] = math.Float64frombits(binary.LittleEndian.Uint64(raw[i*8:]))
	}
	*count += len(values)
	return values, nil
}

func readPackedUint64s(r *pbReader, wire int, count *int, max int64) ([]uint64, error) {
	values, err := readPackedVarints(r, wire, count, max)
	if err != nil {
		return nil, err
	}
	result := make([]uint64, len(values))
	for i, value := range values {
		result[i] = uint64(value)
	}
	return result, nil
}

func resourceCountLimit(limit string, actual, allowed int) error {
	if allowed < 0 || actual <= allowed {
		return fmt.Errorf("%w: invalid limit state", errs.ErrInvalidState)
	}
	return &ResourceLimitError{Limit: limit, Actual: int64(actual), Allowed: int64(allowed)}
}

func resourceCountLimit64(limit string, actual, allowed int64) error {
	if allowed < 0 || actual <= allowed {
		return fmt.Errorf("%w: invalid limit state", errs.ErrInvalidState)
	}
	return &ResourceLimitError{Limit: limit, Actual: actual, Allowed: allowed}
}

func checkedONNXInt(value int64, min, max int64, label string) error {
	if value < min || value > max {
		return fmt.Errorf("%w: %s value %d is outside [%d,%d]", errs.ErrInvalidArgument, label, value, min, max)
	}
	return nil
}
