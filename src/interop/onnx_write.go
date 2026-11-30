package interop

import (
	"encoding/binary"
	"math"
)

func pbEncodeVarint(value uint64) []byte {
	result := make([]byte, 0, 10)
	for value >= 0x80 {
		result = append(result, byte(value)|0x80)
		value >>= 7
	}
	return append(result, byte(value))
}

func pbAppendVarint(destination []byte, field int, value uint64) []byte {
	destination = append(destination, pbEncodeVarint(uint64(field<<3)|pbWireVarint)...)
	return append(destination, pbEncodeVarint(value)...)
}

func pbAppendInt64(destination []byte, field int, value int64) []byte {
	return pbAppendVarint(destination, field, uint64(value))
}

func pbAppendBytes(destination []byte, field int, value []byte) []byte {
	destination = append(destination, pbEncodeVarint(uint64(field<<3)|pbWireBytes)...)
	destination = append(destination, pbEncodeVarint(uint64(len(value)))...)
	return append(destination, value...)
}

func pbAppendString(destination []byte, field int, value string) []byte {
	return pbAppendBytes(destination, field, []byte(value))
}

func pbAppendFixed32(destination []byte, field int, value float32) []byte {
	destination = append(destination, pbEncodeVarint(uint64(field<<3)|pbWire32)...)
	var raw [4]byte
	binary.LittleEndian.PutUint32(raw[:], math.Float32bits(value))
	return append(destination, raw[:]...)
}

func pbAppendPackedInt64s(destination []byte, field int, values []int64) []byte {
	payload := make([]byte, 0, len(values))
	for _, value := range values {
		payload = append(payload, pbEncodeVarint(uint64(value))...)
	}
	return pbAppendBytes(destination, field, payload)
}

func pbAppendPackedFloat32s(destination []byte, field int, values []float32) []byte {
	payload := make([]byte, 0, 4*len(values))
	for _, value := range values {
		var raw [4]byte
		binary.LittleEndian.PutUint32(raw[:], math.Float32bits(value))
		payload = append(payload, raw[:]...)
	}
	return pbAppendBytes(destination, field, payload)
}
