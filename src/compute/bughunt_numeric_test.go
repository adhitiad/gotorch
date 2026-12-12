package compute

import (
	"testing"

	"github.com/adhitiad/gotorch/src/dtype"
)

// Regresi numerik A2: encodeFloat FP16/BF16 membulatkan lewat float32
// (double rounding). Akumulasi float64 tepat di atas halfway harus
// dibulatkan sekali langsung dari float64.
func TestReferenceHalfMatMulSingleRoundingHalfway(t *testing.T) {
	// FP16: 1 + 2^-11 + 2^-30 adalah sedikit di atas halfway antara
	// 1.0 (0x3C00) dan 1+2^-10 (0x3C01); expected 0x3C01.
	a16 := halfArgument(t, dtype.Float16, []float64{1, 0x1p-11, 0x1p-15}, 1, 3)
	b16 := halfArgument(t, dtype.Float16, []float64{1, 1, 0x1p-15}, 3, 1)
	out16 := halfOutput(t, dtype.Float16, 1, 1)
	runHalf(t, dtype.Float16, OpMatMul, []Argument{a16, b16}, out16)
	if got := readHalfFixture(t, out16, dtype.Float16, 1)[0]; got != 1.0009765625 {
		t.Fatalf("FP16 matmul halfway = %v, want 1.0009765625 (0x3C01, single rounding)", got)
	}

	// BF16: 1 + 2^-8 + 2^-30 sedikit di atas halfway BF16; expected
	// 0x3F81 = 1.0078125.
	abf := halfArgument(t, dtype.BFloat16, []float64{1, 0x1p-8, 0x1p-15}, 1, 3)
	bbf := halfArgument(t, dtype.BFloat16, []float64{1, 1, 0x1p-15}, 3, 1)
	outbf := halfOutput(t, dtype.BFloat16, 1, 1)
	runHalf(t, dtype.BFloat16, OpMatMul, []Argument{abf, bbf}, outbf)
	if got := readHalfFixture(t, outbf, dtype.BFloat16, 1)[0]; got != 1.0078125 {
		t.Fatalf("BF16 matmul halfway = %v, want 1.0078125 (0x3F81, single rounding)", got)
	}
}
