package quantization

import (
	"testing"

	"github.com/adhitiad/gotorch/src/tensor"
)

func FuzzDoubleQuantParamsUnmarshalBinary(f *testing.F) {
	src, err := tensor.From[float32]([]float32{1, -2, 3.5, 4.25}, 4)
	if err != nil {
		f.Fatalf("From: %v", err)
	}
	defer src.Close()
	params, err := DoubleQuantize(src, 2)
	if err != nil {
		f.Fatalf("DoubleQuantize: %v", err)
	}
	seed, err := params.MarshalBinary()
	if err != nil {
		f.Fatalf("MarshalBinary: %v", err)
	}
	f.Add(seed)
	f.Add([]byte{0, 0, 0, 0})
	f.Add([]byte(nil))

	f.Fuzz(func(t *testing.T, data []byte) {
		if len(data) > 4096 {
			return
		}
		var p DoubleQuantParams
		if err := p.UnmarshalBinary(data); err != nil {
			return
		}
		if _, err := p.MarshalBinary(); err != nil {
			t.Fatalf("MarshalBinary setelah Unmarshal: %v", err)
		}
	})
}

func FuzzQuantParamsUnmarshalBinary(f *testing.F) {
	valid := QuantParams{Scheme: SchemePerChannel, Axis: 1, Scales: []float64{0.5, 1.0}, ZeroPoints: []int64{0, 1}}
	seed, err := valid.MarshalBinary()
	if err != nil {
		f.Fatalf("MarshalBinary: %v", err)
	}
	f.Add(seed)
	f.Add([]byte{0, 0, 0, 0})
	f.Add([]byte(nil))

	f.Fuzz(func(t *testing.T, data []byte) {
		if len(data) > 4096 {
			return
		}
		var p QuantParams
		if err := p.UnmarshalBinary(data); err != nil {
			return
		}
		if _, err := p.MarshalBinary(); err != nil {
			t.Fatalf("MarshalBinary setelah Unmarshal: %v", err)
		}
	})
}

func FuzzNF4BlockedRoundTrip(f *testing.F) {
	f.Add([]byte{0, 1, 2, 3, 4, 5, 6, 7}, int64(4))
	f.Add([]byte{255, 128, 64, 0}, int64(2))

	f.Fuzz(func(t *testing.T, raw []byte, blockSize int64) {
		if len(raw) == 0 || len(raw) > 64 {
			return
		}
		if blockSize <= 0 || blockSize > 64 {
			return
		}
		vals := make([]float32, len(raw))
		for i, b := range raw {
			vals[i] = float32(int8(b)) / 16.0
		}
		src, err := tensor.From[float32](vals, int64(len(vals)))
		if err != nil {
			t.Fatalf("From: %v", err)
		}
		defer src.Close()
		q, err := QuantizeNF4Blocked(src, blockSize)
		if err != nil {
			return
		}
		out, err := DequantizeNF4Blocked(q)
		if err != nil {
			t.Fatalf("DequantizeNF4Blocked: %v", err)
		}
		out.Close()
	})
}
