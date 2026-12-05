package tensor

import (
	"math"
	"testing"
)

func TestFloat32ToFloat16BitsRounding(t *testing.T) {
	nan32 := float32(math.NaN())
	cases := []struct {
		name string
		in   float32
		want Float16Bits
	}{
		{"zero", 0, 0x0000},
		{"negative zero", float32(math.Copysign(0, -1)), 0x8000},
		{"one", 1, 0x3C00},
		{"negative", -2.5, 0xC100},
		{"max finite", 65504, 0x7BFF},
		{"below overflow midpoint", 65519, 0x7BFF},
		{"overflow midpoint", 65520, 0x7C00},
		{"positive infinity", float32(math.Inf(1)), 0x7C00},
		{"negative infinity", float32(math.Inf(-1)), 0xFC00},
		{"nan", nan32, 0x7E00},
		{"min subnormal", float32(math.Pow(2, -24)), 0x0001},
		{"half min subnormal", float32(math.Pow(2, -25)), 0x0000},
		{"round subnormal up", float32(3 * math.Pow(2, -25)), 0x0002},
		{"tie to even down", 2049, 0x6800},
		{"tie to even up", 2051, 0x6802},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			if got := Float32ToFloat16Bits(tc.in); got != tc.want {
				t.Fatalf("Float32ToFloat16Bits(%g) = 0x%04X, want 0x%04X", tc.in, uint16(got), uint16(tc.want))
			}
			back := Float16BitsToFloat32(tc.want)
			if math.IsNaN(float64(tc.in)) {
				if !math.IsNaN(float64(back)) {
					t.Fatalf("NaN did not round-trip: %g", back)
				}
				return
			}
			rounded := float32(0)
			if tc.want != 0x7C00 && tc.want != 0xFC00 {
				rounded = Float16BitsToFloat32(Float32ToFloat16Bits(tc.in))
			} else {
				rounded = Float16BitsToFloat32(tc.want)
			}
			if rounded != back {
				t.Fatalf("decode mismatch: %g vs %g", rounded, back)
			}
		})
	}
}

func TestFloat32ToBFloat16BitsRounding(t *testing.T) {
	cases := []struct {
		name string
		in   float32
		want BFloat16Bits
	}{
		{"zero", 0, 0x0000},
		{"one", 1, 0x3F80},
		{"negative", -2.5, 0xC020},
		{"tie to even down", 1.00390625, 0x3F80},
		{"tie to even up", 1.01171875, 0x3F82},
		{"large", 65536, 0x4780},
		{"positive infinity", float32(math.Inf(1)), 0x7F80},
		{"nan", float32(math.NaN()), 0x7FC0},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			if got := Float32ToBFloat16Bits(tc.in); got != tc.want {
				t.Fatalf("Float32ToBFloat16Bits(%g) = 0x%04X, want 0x%04X", tc.in, uint16(got), uint16(tc.want))
			}
			back := BFloat16BitsToFloat32(tc.want)
			if math.IsNaN(float64(tc.in)) {
				if !math.IsNaN(float64(back)) {
					t.Fatalf("NaN did not round-trip: %g", back)
				}
				return
			}
			if got := BFloat16BitsToFloat32(Float32ToBFloat16Bits(tc.in)); got != back {
				t.Fatalf("decode mismatch: %g vs %g", got, back)
			}
		})
	}
}

func TestBFloat16SubnormalDecode(t *testing.T) {
	// bfloat16 subnormal terkecil = 2^-133.
	if got := BFloat16BitsToFloat32(0x0001); got != float32(math.Pow(2, -133)) {
		t.Fatalf("min bf16 subnormal = %g, want 2^-133", got)
	}
}
