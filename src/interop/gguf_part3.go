package interop

import (
	"encoding/binary"
	"fmt"
	"math"

	"github.com/adhitiad/gotorch/src/errs"
)

func ggufMinScalarBytes(kind GGUFValueType) int64 {
	switch kind {
	case GGUFValueUint8, GGUFValueInt8, GGUFValueBool:
		return 1
	case GGUFValueUint16, GGUFValueInt16:
		return 2
	case GGUFValueUint32, GGUFValueInt32, GGUFValueFloat32:
		return 4
	case GGUFValueUint64, GGUFValueInt64, GGUFValueFloat64, GGUFValueString:
		return 8
	default:
		return 0
	}
}

func (c *ggufCursor) readMetadataScalar(kind GGUFValueType, limits GGUFLimits) (GGUFValue, error) {
	switch kind {
	case GGUFValueUint8:
		data, err := c.readBytes(1)
		if err != nil {
			return GGUFValue{}, err
		}
		return GGUFValue{Type: kind, UInt64: uint64(data[0])}, nil
	case GGUFValueInt8:
		data, err := c.readBytes(1)
		if err != nil {
			return GGUFValue{}, err
		}
		return GGUFValue{Type: kind, Int64: int64(int8(data[0]))}, nil
	case GGUFValueUint16:
		data, err := c.readBytes(2)
		if err != nil {
			return GGUFValue{}, err
		}
		return GGUFValue{Type: kind, UInt64: uint64(binary.LittleEndian.Uint16(data))}, nil
	case GGUFValueInt16:
		data, err := c.readBytes(2)
		if err != nil {
			return GGUFValue{}, err
		}
		return GGUFValue{Type: kind, Int64: int64(int16(binary.LittleEndian.Uint16(data)))}, nil
	case GGUFValueUint32:
		value, err := c.readUint32()
		if err != nil {
			return GGUFValue{}, err
		}
		return GGUFValue{Type: kind, UInt64: uint64(value)}, nil
	case GGUFValueInt32:
		value, err := c.readUint32()
		if err != nil {
			return GGUFValue{}, err
		}
		return GGUFValue{Type: kind, Int64: int64(int32(value))}, nil
	case GGUFValueFloat32:
		value, err := c.readUint32()
		if err != nil {
			return GGUFValue{}, err
		}
		return GGUFValue{Type: kind, Float64: float64(math.Float32frombits(value))}, nil
	case GGUFValueBool:
		data, err := c.readBytes(1)
		if err != nil {
			return GGUFValue{}, err
		}
		if data[0] > 1 {
			return GGUFValue{}, fmt.Errorf("%w: GGUF bool metadata byte %d is invalid", errs.ErrInvalidSerialization, data[0])
		}
		return GGUFValue{Type: kind, Bool: data[0] != 0}, nil
	case GGUFValueString:
		text, err := c.readString(limits)
		if err != nil {
			return GGUFValue{}, err
		}
		return GGUFValue{Type: kind, String: text}, nil
	case GGUFValueUint64:
		value, err := c.readUint64()
		if err != nil {
			return GGUFValue{}, err
		}
		return GGUFValue{Type: kind, UInt64: value}, nil
	case GGUFValueInt64:
		value, err := c.readUint64()
		if err != nil {
			return GGUFValue{}, err
		}
		return GGUFValue{Type: kind, Int64: int64(value)}, nil
	case GGUFValueFloat64:
		value, err := c.readUint64()
		if err != nil {
			return GGUFValue{}, err
		}
		return GGUFValue{Type: kind, Float64: math.Float64frombits(value)}, nil
	default:
		return GGUFValue{}, fmt.Errorf("%w: GGUF metadata type %d is invalid", errs.ErrInvalidSerialization, uint32(kind))
	}
}
