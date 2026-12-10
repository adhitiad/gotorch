package tensor

import (
	"math"
	"testing"
)

// Konversi float32 NaN dengan payload besar tidak boleh membulat
// menjadi Inf atau nol: hasil tetap NaN (tanda dipertahankan).
func TestBughuntFloat32ToBFloat16NaNPayloadsStayNaN(t *testing.T) {
	for _, bits := range []uint32{0x7FFFFFFF, 0xFFFFFFFF, 0xFFC00001} {
		got := Float32ToBFloat16Bits(math.Float32frombits(bits))
		back := BFloat16BitsToFloat32(got)
		if !math.IsNaN(float64(back)) {
			t.Fatalf("bits %#x -> bf16 %#04x (%v), want NaN", bits, uint16(got), back)
		}
		if math.Signbit(float64(back)) != math.Signbit(float64(math.Float32frombits(bits))) {
			t.Fatalf("bits %#x -> bf16 %#04x kehilangan tanda NaN", bits, uint16(got))
		}
	}
	// Nilai finite tetap membulat normal (contoh: 1.0 -> 0x3F80).
	if got := Float32ToBFloat16Bits(1.0); uint16(got) != 0x3F80 {
		t.Fatalf("1.0 -> %#04x, want 0x3F80", uint16(got))
	}
}
