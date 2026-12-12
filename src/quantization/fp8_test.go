package quantization

import (
	"encoding/hex"
	"errors"
	"math"
	"strconv"
	"testing"

	"github.com/adhitiad/gotorch/src/errs"
	"github.com/adhitiad/gotorch/src/tensor"
)

func fp8GoldenTable(t *testing.T, encoded string) []uint32 {
	t.Helper()
	raw, err := hex.DecodeString(encoded)
	if err != nil {
		t.Fatalf("decode golden hex: %v", err)
	}
	if len(raw) != 256*4 {
		t.Fatalf("golden table bytes = %d, want %d", len(raw), 256*4)
	}
	bits := make([]uint32, 256)
	for i := range bits {
		v, err := strconv.ParseUint(encoded[i*8:i*8+8], 16, 32)
		if err != nil {
			t.Fatalf("parse golden bits %d: %v", i, err)
		}
		bits[i] = uint32(v)
	}
	return bits
}

func fp8IsNaNBits(bits uint32) bool {
	return bits&0x7F800000 == 0x7F800000 && bits&0x007FFFFF != 0
}

// TestDecodeFP8AgainstTorchGolden membandingkan seluruh 256 nilai byte
// kedua format terhadap konversi float32 PyTorch (referensi independen).
// NaN dibandingkan per kelas; nilai lain termasuk ±Inf dan ±0 harus sama
// bit-per-bit.
func TestDecodeFP8AgainstTorchGolden(t *testing.T) {
	cases := []struct {
		format FP8Format
		hex    string
	}{
		{FP8E4M3FN, fp8E4M3FNGoldenHex},
		{FP8E5M2, fp8E5M2GoldenHex},
	}
	for _, tc := range cases {
		want := fp8GoldenTable(t, tc.hex)
		for b := 0; b < 256; b++ {
			got, err := DecodeFP8ByteToFloat32(tc.format, byte(b))
			if err != nil {
				t.Fatalf("format %s byte %#02x: %v", tc.format, b, err)
			}
			gotBits := math.Float32bits(got)
			if fp8IsNaNBits(want[b]) {
				if !fp8IsNaNBits(gotBits) {
					t.Fatalf("format %s byte %#02x: got bits %#08x (%v), want NaN class", tc.format, b, gotBits, got)
				}
				continue
			}
			if gotBits != want[b] {
				t.Fatalf("format %s byte %#02x: got bits %#08x (%v), want %#08x", tc.format, b, gotBits, got, want[b])
			}
		}
	}
}

func TestDecodeFP8SpecSpots(t *testing.T) {
	// E4M3FN: maksimum 448 (0x7E), NaN hanya 0x7F/0xFF, subnormal terkecil 2^-9.
	if v, _ := DecodeFP8ByteToFloat32(FP8E4M3FN, 0x7E); v != 448 {
		t.Fatalf("e4m3 0x7E = %v, want 448", v)
	}
	if v, _ := DecodeFP8ByteToFloat32(FP8E4M3FN, 0x01); v != 1.0/512.0 {
		t.Fatalf("e4m3 0x01 = %v, want 1/512", v)
	}
	for _, b := range []byte{0x7F, 0xFF} {
		if v, _ := DecodeFP8ByteToFloat32(FP8E4M3FN, b); !math.IsNaN(float64(v)) {
			t.Fatalf("e4m3 %#02x = %v, want NaN", b, v)
		}
	}
	// E4M3FN tidak memiliki Infinity: tidak ada byte yang menghasilkan Inf.
	for b := 0; b < 256; b++ {
		if v, _ := DecodeFP8ByteToFloat32(FP8E4M3FN, byte(b)); math.IsInf(float64(v), 0) {
			t.Fatalf("e4m3fn byte %#02x produced Inf", b)
		}
	}
	// E5M2: 0x7C = +Inf, 0xFC = -Inf, 0x7E = NaN, 0x01 = subnormal 2^-16.
	if v, _ := DecodeFP8ByteToFloat32(FP8E5M2, 0x7C); !math.IsInf(float64(v), 1) {
		t.Fatalf("e5m2 0x7C = %v, want +Inf", v)
	}
	if v, _ := DecodeFP8ByteToFloat32(FP8E5M2, 0xFC); !math.IsInf(float64(v), -1) {
		t.Fatalf("e5m2 0xFC = %v, want -Inf", v)
	}
	if v, _ := DecodeFP8ByteToFloat32(FP8E5M2, 0x7E); !math.IsNaN(float64(v)) {
		t.Fatalf("e5m2 0x7E = %v, want NaN", v)
	}
	if v, _ := DecodeFP8ByteToFloat32(FP8E5M2, 0x01); v != 1.0/65536.0 {
		t.Fatalf("e5m2 0x01 = %v, want 1/65536", v)
	}
	// Signed zero dipertahankan di kedua format.
	if v, _ := DecodeFP8ByteToFloat32(FP8E5M2, 0x80); math.Float32bits(v) != 0x80000000 {
		t.Fatalf("e5m2 0x80 bits = %#08x, want negative zero", math.Float32bits(v))
	}
	if _, err := DecodeFP8ByteToFloat32(FP8Format(99), 0x00); !errors.Is(err, errs.ErrUnsupportedOperation) {
		t.Fatalf("unknown format error = %v, want ErrUnsupportedOperation", err)
	}
}

func TestDequantizeFP8Weight(t *testing.T) {
	packed, err := tensor.From([]uint8{0x38, 0x40, 0xC0, 0x01}, 2, 2)
	if err != nil {
		t.Fatalf("tensor.From packed: %v", err)
	}
	defer packed.Close()
	out, err := DequantizeFP8Weight(packed, 2.0, FP8E5M2)
	if err != nil {
		t.Fatalf("DequantizeFP8Weight: %v", err)
	}
	defer out.Close()
	values, err := tensor.Read[float32](out)
	if err != nil {
		t.Fatalf("Read out: %v", err)
	}
	// e5m2: 0x38=0.5, 0x40=2, 0xC0=-2, 0x01=2^-16; dikali scale 2.
	want := []float32{1, 4, -4, 2.0 / 65536.0}
	for i := range want {
		if values[i] != want[i] {
			t.Fatalf("out[%d] = %v, want %v", i, values[i], want[i])
		}
	}
	// Input borrowed tetap terbuka.
	if _, err := tensor.Read[uint8](packed); err != nil {
		t.Fatalf("packed input must remain open: %v", err)
	}

	if _, err := DequantizeFP8Weight(packed, -1, FP8E5M2); !errors.Is(err, errs.ErrInvalidArgument) {
		t.Fatalf("negative scale error = %v, want ErrInvalidArgument", err)
	}
	if _, err := DequantizeFP8Weight(packed, float32(math.NaN()), FP8E5M2); !errors.Is(err, errs.ErrInvalidArgument) {
		t.Fatalf("NaN scale error = %v, want ErrInvalidArgument", err)
	}
	if _, err := DequantizeFP8Weight(packed, 1, FP8Format(42)); !errors.Is(err, errs.ErrUnsupportedOperation) {
		t.Fatalf("bad format error = %v, want ErrUnsupportedOperation", err)
	}
	// Zero scale sah dan menghasilkan nol.
	zeroOut, err := DequantizeFP8Weight(packed, 0, FP8E4M3FN)
	if err != nil {
		t.Fatalf("zero scale: %v", err)
	}
	defer zeroOut.Close()
	zeroValues, err := tensor.Read[float32](zeroOut)
	if err != nil {
		t.Fatalf("Read zero out: %v", err)
	}
	for i, v := range zeroValues {
		if v != 0 {
			t.Fatalf("zero scale out[%d] = %v, want 0", i, v)
		}
	}
}
