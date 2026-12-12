package tensor

import (
	"math"
	"testing"

	"github.com/adhitiad/gotorch/src/dtype"
)

// Regresi B12: cast float64 -> binary16/bfloat16 harus satu kali
// pembulatan round-to-nearest-even dari presisi sumber, bukan lewat
// perantara float32 (double rounding dapat salah 1 ulp).
func TestFloat64ToFloat16BitsSingleRounding(t *testing.T) {
	// Sedikit di atas halfway antara 1.0 (0x3C00) dan 1+2^-10 (0x3C01):
	// pembulatan langsung menaik. Lewat float32 nilai ini menjadi tepat
	// halfway dan ties-to-even membulatkan turun (hasil lama salah).
	aboveHalfway := 1.0 + 0x1p-11 + 0x1p-30
	if got := Float64ToFloat16Bits(aboveHalfway); got != Float16Bits(0x3C01) {
		t.Fatalf("Float64ToFloat16Bits(above halfway) = %#04x, want 0x3c01", uint16(got))
	}
	// Tepat halfway: ties-to-even ke 0x3C00 (genap).
	if got := Float64ToFloat16Bits(1.0 + 0x1p-11); got != Float16Bits(0x3C00) {
		t.Fatalf("Float64ToFloat16Bits(exact halfway) = %#04x, want 0x3c00", uint16(got))
	}
	// Sedikit di bawah halfway: tetap turun.
	if got := Float64ToFloat16Bits(1.0 + 0x1p-11 - 0x1p-30); got != Float16Bits(0x3C00) {
		t.Fatalf("Float64ToFloat16Bits(below halfway) = %#04x, want 0x3c00", uint16(got))
	}
	// Overflow tie: 65520 adalah halfway antara max finite 65504 dan
	// 65536 (overflow tak terhingga); ties-to-even ke Inf.
	if got := Float64ToFloat16Bits(65520); got != Float16Bits(0x7C00) {
		t.Fatalf("Float64ToFloat16Bits(65520) = %#04x, want 0x7c00 (+Inf)", uint16(got))
	}
	if got := Float64ToFloat16Bits(65519); got != Float16Bits(0x7BFF) {
		t.Fatalf("Float64ToFloat16Bits(65519) = %#04x, want 0x7bff (max finite)", uint16(got))
	}
	// Subnormal terkecil binary16 adalah 2^-24; halfway 2^-25 ties ke nol.
	if got := Float64ToFloat16Bits(0x1p-25); got != Float16Bits(0x0000) {
		t.Fatalf("Float64ToFloat16Bits(2^-25) = %#04x, want 0 (ties to even)", uint16(got))
	}
	if got := Float64ToFloat16Bits(0x1p-24); got != Float16Bits(0x0001) {
		t.Fatalf("Float64ToFloat16Bits(2^-24) = %#04x, want 0x0001", uint16(got))
	}
	if got := Float64ToFloat16Bits(math.Copysign(0, -1)); got != Float16Bits(0x8000) {
		t.Fatalf("Float64ToFloat16Bits(-0) = %#04x, want 0x8000", uint16(got))
	}
}

func TestFloat64ToBFloat16BitsSingleRounding(t *testing.T) {
	// BF16 mempertahankan 7 bit mantissa: halfway antara 1.0 (0x3F80)
	// dan 1+2^-7 (0x3F81) adalah 1+2^-8. Nilai sedikit di atasnya
	// harus naik; lewat float32 contoh di bawah tepat menjadi
	// halfway dan ties-to-even membulatkan turun.
	aboveHalfway := 1.0 + 0x1p-8 + 0x1p-40
	if got := Float64ToBFloat16Bits(aboveHalfway); got != BFloat16Bits(0x3F81) {
		t.Fatalf("Float64ToBFloat16Bits(above halfway) = %#04x, want 0x3f81", uint16(got))
	}
	if got := Float64ToBFloat16Bits(1.0 + 0x1p-8); got != BFloat16Bits(0x3F80) {
		t.Fatalf("Float64ToBFloat16Bits(exact halfway) = %#04x, want 0x3f80", uint16(got))
	}
	// Overflow max finite bf16 -> Inf saat pembulatan melewati batas.
	maxFinite := math.Float64frombits(0x7FEF_FFFF_FFFF_FFFF)
	if got := Float64ToBFloat16Bits(maxFinite); got != BFloat16Bits(0x7F80) {
		t.Fatalf("Float64ToBFloat16Bits(maxFinite) = %#04x, want 0x7f80 (+Inf)", uint16(got))
	}
	// NaN dengan payload hanya di bit rendah tidak boleh menjadi Inf.
	lowPayloadNaN := math.Float64frombits(0x7FF0_0000_0000_0001)
	got := Float64ToBFloat16Bits(lowPayloadNaN)
	if got>>7 != 0xFF || got&0x7F == 0 {
		t.Fatalf("Float64ToBFloat16Bits(low-payload NaN) = %#04x, want NaN pattern", uint16(got))
	}
}

func TestCastFloat64ToFloat16UsesSingleRounding(t *testing.T) {
	src, err := From([]float64{1.0 + 0x1p-11 + 0x1p-30}, 1)
	if err != nil {
		t.Fatal(err)
	}
	defer src.Close()
	out, err := Cast(src, dtype.Float16)
	if err != nil {
		t.Fatal(err)
	}
	defer out.Close()
	bits, err := Read[Float16Bits](out)
	if err != nil {
		t.Fatal(err)
	}
	if bits[0] != Float16Bits(0x3C01) {
		t.Fatalf("Cast float64->float16 bits = %#04x, want 0x3c01", uint16(bits[0]))
	}
}
