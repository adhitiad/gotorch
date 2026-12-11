package training

import (
	"encoding/binary"
	"math"

	"github.com/adhitiad/gotorch/src/errs"
)

// sortStrings mengurutkan slice string secara leksikografis (in-place).
func sortStrings(names []string) {
	for i := 0; i < len(names); i++ {
		for j := i + 1; j < len(names); j++ {
			if names[j] < names[i] {
				names[i], names[j] = names[j], names[i]
			}
		}
	}
}

// decodeString membaca string dengan panjang uint32 dari data pada offset.
func decodeString(data []byte, offset int) (string, int, error) {
	if offset+4 > len(data) {
		return "", 0, errs.ErrInvalidSerialization
	}
	length := int(binary.LittleEndian.Uint32(data[offset:]))
	offset += 4
	if length < 1 || length > maxCheckpointMetadataBytes || length > len(data)-offset {
		return "", 0, errs.ErrInvalidSerialization
	}
	name := string(data[offset : offset+length])
	return name, offset + length, nil
}

// appendUint32 menambahkan uint32 little-endian ke buffer.
func appendUint32(buffer []byte, value uint32) []byte {
	var encoded [4]byte
	binary.LittleEndian.PutUint32(encoded[:], value)
	return append(buffer, encoded[:]...)
}

// appendUint64 menambahkan uint64 little-endian ke buffer.
func appendUint64(buffer []byte, value uint64) []byte {
	var encoded [8]byte
	binary.LittleEndian.PutUint64(encoded[:], value)
	return append(buffer, encoded[:]...)
}

// appendInt64 menambahkan int64 little-endian ke buffer.
func appendInt64(buffer []byte, value int64) []byte {
	return appendUint64(buffer, uint64(value))
}

// appendFloat64 menambahkan float64 little-endian ke buffer.
func appendFloat64(buffer []byte, value float64) []byte {
	return appendUint64(buffer, math.Float64bits(value))
}

// decodeBoundedBytes membaca field biner berawalan panjang uint64 dengan
// batas maksimum, sesuai penulisan MarshalBinary versi saat ini.
func decodeBoundedBytes(body []byte, offset int, maxLen uint64) ([]byte, int, error) {
	if offset+8 > len(body) {
		return nil, 0, errs.ErrInvalidSerialization
	}
	length := binary.LittleEndian.Uint64(body[offset:])
	offset += 8
	if length > maxLen || length > uint64(len(body)-offset) {
		return nil, 0, errs.ErrInvalidSerialization
	}
	value := make([]byte, length)
	copy(value, body[offset:offset+int(length)])
	return value, offset + int(length), nil
}
