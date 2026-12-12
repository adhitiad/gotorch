package quantization

import (
	"errors"
	"math"
	"testing"

	"github.com/adhitiad/gotorch/src/errs"
	"github.com/adhitiad/gotorch/src/tensor"
)

func TestDecodeE2M1AndE8M0(t *testing.T) {
	want := []float32{0, 0.5, 1, 1.5, 2, 3, 4, 6, 0, -0.5, -1, -1.5, -2, -3, -4, -6}
	for code := 0; code < 16; code++ {
		got := DecodeE2M1Value(uint8(code))
		if code == 8 {
			if math.Float32bits(got) != 0x80000000 {
				t.Fatalf("code 8 bits = %#08x, want negative zero", math.Float32bits(got))
			}
			continue
		}
		if got != want[code] {
			t.Fatalf("E2M1 code %d = %v, want %v", code, got, want[code])
		}
	}
	// Tidak ada Infinity/NaN pada E2M1 OCP mana pun.
	for code := 0; code < 16; code++ {
		v := DecodeE2M1Value(uint8(code))
		if math.IsInf(float64(v), 0) || math.IsNaN(float64(v)) {
			t.Fatalf("E2M1 code %d produced Inf/NaN: %v", code, v)
		}
	}
	if v, ok := DecodeE8M0Scale(127); !ok || v != 1 {
		t.Fatalf("E8M0 127 = %v ok=%v, want 1", v, ok)
	}
	if v, ok := DecodeE8M0Scale(0); !ok || v != float32(math.Ldexp(1, -127)) {
		t.Fatalf("E8M0 0 = %v ok=%v, want 2^-127", v, ok)
	}
	if _, ok := DecodeE8M0Scale(0xFF); ok {
		t.Fatalf("E8M0 0xFF must be the forbidden NaN encoding")
	}
}

func mxfp4Tensor(t *testing.T, values []uint8, dims ...int64) *tensor.Tensor {
	t.Helper()
	value, err := tensor.From(values, dims...)
	if err != nil {
		t.Fatalf("tensor.From: %v", err)
	}
	t.Cleanup(func() { _ = value.Close() })
	return value
}

// Fixture tangan: out=1, in=64 (2 grup @32). Byte0 = codes [1,2] (low,hi),
// byte1 = [0xF, 0x8] (-6, -0), sisanya kode 0. Skala grup0=2^1 (byte128),
// grup1=2^-1 (byte126).
func TestDequantizeMXFP4WeightGolden(t *testing.T) {
	packed := make([]uint8, 32)
	packed[0] = 0x21
	packed[1] = 0x8F
	packedBytes := mxfp4Tensor(t, packed, 1, 32)
	scales := mxfp4Tensor(t, []uint8{128, 126}, 1, 2)
	out, err := DequantizeMXFP4Weight(packedBytes, scales, MXFP4Config{})
	if err != nil {
		t.Fatalf("DequantizeMXFP4Weight: %v", err)
	}
	defer out.Close()
	values, err := tensor.Read[float32](out)
	if err != nil {
		t.Fatalf("Read out: %v", err)
	}
	if len(values) != 64 {
		t.Fatalf("out len = %d, want 64", len(values))
	}
	// col0: code1=0.5 *2 =1; col1: code2=1*2=2; col2: code15=-6*2=-12; col3: code8=-0*2=-0
	if values[0] != 1 || values[1] != 2 || values[2] != -12 {
		t.Fatalf("first values = %v %v %v, want 1 2 -12", values[0], values[1], values[2])
	}
	if math.Float32bits(values[3]) != 0x80000000 {
		t.Fatalf("col3 bits = %#08x, want -0", math.Float32bits(values[3]))
	}
	// Grup kedua berskala 0.5: col32 code0 = 0.
	if values[32] != 0 {
		t.Fatalf("col32 = %v, want 0", values[32])
	}
}

func TestDequantizeMXFP4WeightPartialAndRejections(t *testing.T) {
	// Grup parsial: in=40 lewat config eksplisit; packed [1,20], scales [1,2].
	packed := make([]uint8, 20)
	packed[19] = 0x06 // col38 code6=4 (low), col39 code0 (high, padding diabaikan untuk in=40? hi=0)
	packedBytes := mxfp4Tensor(t, packed, 1, 20)
	scales := mxfp4Tensor(t, []uint8{127, 127}, 1, 2)
	out, err := DequantizeMXFP4Weight(packedBytes, scales, MXFP4Config{InFeatures: 40})
	if err != nil {
		t.Fatalf("partial MXFP4: %v", err)
	}
	defer out.Close()
	values, err := tensor.Read[float32](out)
	if err != nil {
		t.Fatalf("Read partial: %v", err)
	}
	if len(values) != 40 || values[38] != 4 || values[39] != 0 {
		t.Fatalf("partial values[38]=%v [39]=%v len=%d, want 4 0 40", values[38], values[39], len(values))
	}

	// Skala 0xFF ditolak.
	badScales := mxfp4Tensor(t, []uint8{0xFF, 127}, 1, 2)
	if _, err := DequantizeMXFP4Weight(packedBytes, badScales, MXFP4Config{InFeatures: 40}); !errors.Is(err, errs.ErrInvalidArgument) {
		t.Fatalf("0xFF scale error = %v, want ErrInvalidArgument", err)
	}
	// Bentuk tidak konsisten ditolak sebelum alokasi hasil.
	wrongScales := mxfp4Tensor(t, []uint8{127}, 1, 1)
	if _, err := DequantizeMXFP4Weight(packedBytes, wrongScales, MXFP4Config{InFeatures: 40}); !errors.Is(err, errs.ErrInvalidArgument) {
		t.Fatalf("wrong scales shape error = %v, want ErrInvalidArgument", err)
	}
	// InFeatures negatif ditolak.
	if _, err := DequantizeMXFP4Weight(packedBytes, scales, MXFP4Config{InFeatures: -1}); !errors.Is(err, errs.ErrInvalidArgument) {
		t.Fatalf("negative inFeatures error = %v, want ErrInvalidArgument", err)
	}
}
