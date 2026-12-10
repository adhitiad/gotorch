package compute

import (
	"encoding/binary"
	"testing"
)

// BenchmarkPackedMatVecQ4_0 mengukur jalur packed yang dipakai
// PackedLinear GGUF pada bentuk representatif proyeksi model kecil.
func BenchmarkPackedMatVecQ4_0(b *testing.B) {
	const inDim = 896
	const outDim = 1024
	rowBytes, err := PackedRowBytes(PackedGGMLQ4_0, inDim)
	if err != nil {
		b.Fatal(err)
	}
	packed := make([]byte, int(rowBytes)*outDim)
	for row := 0; row < outDim; row++ {
		base := row * int(rowBytes)
		for blk := 0; blk < int(rowBytes); blk += 18 {
			binary.LittleEndian.PutUint16(packed[base+blk:base+blk+2], 0x2C00)
			for i := 2; i < 18; i++ {
				packed[base+blk+i] = 0x88
			}
		}
	}
	input := make([]float32, inDim)
	for i := range input {
		input[i] = float32(i%11) * 0.01
	}
	if _, err := PackedMatVec(input, packed, PackedGGMLQ4_0, inDim, outDim); err != nil {
		b.Fatal(err)
	}
	b.SetBytes(int64(len(packed)))
	b.ReportAllocs()
	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		out, err := PackedMatVec(input, packed, PackedGGMLQ4_0, inDim, outDim)
		if err != nil {
			b.Fatal(err)
		}
		if len(out) != outDim {
			b.Fatalf("out %d", len(out))
		}
	}
}
