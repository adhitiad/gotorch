package compute

import (
	"encoding/binary"
	"math"
	"testing"
)

func TestPackedDotF32(t *testing.T) {
	packed := make([]byte, 8)
	binary.LittleEndian.PutUint32(packed[0:], math.Float32bits(1))
	binary.LittleEndian.PutUint32(packed[4:], math.Float32bits(2))
	dot, err := PackedDot([]float32{3, 4}, PackedGGMLF32, packed)
	if err != nil {
		t.Fatal(err)
	}
	if dot != 11 {
		t.Fatalf("dot=%v want 11", dot)
	}
}

func TestPackedMatVecValidation(t *testing.T) {
	if _, err := PackedDot([]float32{1}, PackedGGMLType(99), []byte{0}); err == nil {
		t.Fatal("tipe tidak didukung harus gagal")
	}
	if _, err := PackedMatVec([]float32{1, 2}, []byte{0}, PackedGGMLF32, 2, 2); err == nil {
		t.Fatal("panjang packed salah harus gagal")
	}
	if _, err := PackedRowBytes(PackedGGMLQ4_0, 31); err == nil {
		t.Fatal("elemen bukan kelipatan blok Q4_0 harus gagal")
	}
}
