package audio

import (
	"bytes"
	"encoding/binary"
	"testing"
)

func FuzzDecodeWAVBytes(f *testing.F) {
	var buf bytes.Buffer
	samples := []int16{0, 1000, -1000, 2000}
	dataSize := int32(len(samples) * 2)
	write := func(v interface{}) { _ = binary.Write(&buf, binary.LittleEndian, v) }
	buf.WriteString("RIFF")
	write(dataSize + 36)
	buf.WriteString("WAVE")
	buf.WriteString("fmt ")
	write(int32(16))
	write(int16(1))
	write(int16(1))
	write(int32(8000))
	write(int32(16000))
	write(int16(2))
	write(int16(16))
	buf.WriteString("data")
	write(dataSize)
	for _, s := range samples {
		write(s)
	}
	f.Add(buf.Bytes())
	f.Add([]byte("RIFFxxxxWAVEfmt bad"))
	f.Add([]byte(nil))

	f.Fuzz(func(t *testing.T, data []byte) {
		if len(data) > 1<<20 {
			return
		}
		tensorValue, _, err := DecodeWAVBytes(data, DefaultWavLimits())
		if err != nil {
			return
		}
		_ = tensorValue.Close()
	})
}
