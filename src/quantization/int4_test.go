package quantization

import (
	"testing"

	"github.com/adhitiad/gotorch/src/dtype"
	"github.com/adhitiad/gotorch/src/tensor"
)

func TestInt4NibblePacking(t *testing.T) {
	// Packing: high=7, low=-8 -> byte = (15 << 4) | 0 = 0xF0.
	b := packInt4Bytes(7, -8)
	if b != 0xF0 {
		t.Fatalf("packInt4Bytes(7, -8) = 0x%02X, want 0xF0", b)
	}
	// Unpacking: 0xF0 -> high=7, low=-8.
	high, low := unpackInt4Bytes(0xF0)
	if high != 7 || low != -8 {
		t.Fatalf("unpackInt4Bytes(0xF0) = (%d, %d), want (7, -8)", high, low)
	}

	// Packing: high=0, low=0 -> nibbles 8, 8 -> byte = 0x88.
	b = packInt4Bytes(0, 0)
	if b != 0x88 {
		t.Fatalf("packInt4Bytes(0, 0) = 0x%02X, want 0x88", b)
	}
	high, low = unpackInt4Bytes(0x88)
	if high != 0 || low != 0 {
		t.Fatalf("unpackInt4Bytes(0x88) = (%d, %d), want (0, 0)", high, low)
	}

	// Round-trip semua nilai int4.
	for v := Int4Min; v <= Int4Max; v++ {
		n := int4ToUint8Nibble(int8(v))
		back := uint8NibbleToInt4(n)
		if back != int8(v) {
			t.Fatalf("round-trip int4 %d -> nibble %d -> %d", v, n, back)
		}
	}
}

func TestQuantizeInt4PerTensor(t *testing.T) {
	ts, err := tensor.From[float32]([]float32{1.0, -2.0, 3.0, -4.0}, 4)
	if err != nil {
		t.Fatalf("tensor.From: %v", err)
	}
	defer ts.Close()

	params := QuantParams{
		Scheme:     SchemePerTensor,
		Scales:     []float64{0.5},
		ZeroPoints: []int64{0},
		Rounding:   RoundingNearest,
	}

	out, err := QuantizeInt4(ts, params)
	if err != nil {
		t.Fatalf("QuantizeInt4: %v", err)
	}
	defer out.Close()

	meta, err := out.Metadata()
	if err != nil {
		t.Fatalf("out.Metadata: %v", err)
	}
	if meta.DType() != dtype.Uint8 {
		t.Fatalf("out dtype = %s, want uint8", meta.DType())
	}

	// 4 elemen -> 2 bytes.
	// q = round(x / 0.5): [2, -4, 6, -8]
	// byte 0: pack(2, -4) = (10 << 4) | 4 = 0xA4
	// byte 1: pack(6, -8) = (14 << 4) | 0 = 0xE0
	expected := []uint8{0xA4, 0xE0}
	values, err := tensor.Read[uint8](out)
	if err != nil {
		t.Fatalf("Read: %v", err)
	}
	for i, v := range expected {
		if values[i] != v {
			t.Fatalf("values[%d] = 0x%02X, want 0x%02X", i, values[i], v)
		}
	}

	// Dequantize kembali.
	back, err := DequantizeInt4(out, params)
	if err != nil {
		t.Fatalf("DequantizeInt4: %v", err)
	}
	defer back.Close()
	bvalues, err := tensor.Read[float32](back)
	if err != nil {
		t.Fatalf("read back: %v", err)
	}
	// [2, -4, 6, -8] * 0.5 = [1.0, -2.0, 3.0, -4.0]
	expectedF := []float32{1.0, -2.0, 3.0, -4.0}
	for i, v := range expectedF {
		if bvalues[i] != v {
			t.Fatalf("bvalues[%d] = %g, want %g", i, bvalues[i], v)
		}
	}
}

func TestQuantizeInt4Clamping(t *testing.T) {
	// Nilai 100.0 dengan skala 1.0 -> q = 100, clamp ke 7.
	ts, err := tensor.From[float32]([]float32{100.0, -100.0}, 2)
	if err != nil {
		t.Fatalf("tensor.From: %v", err)
	}
	defer ts.Close()

	params := QuantParams{
		Scheme:     SchemePerTensor,
		Scales:     []float64{1.0},
		ZeroPoints: []int64{0},
	}
	out, err := QuantizeInt4(ts, params)
	if err != nil {
		t.Fatalf("QuantizeInt4: %v", err)
	}
	defer out.Close()

	// 2 elemen -> 1 byte: pack(7, -8) = 0xF0.
	expected := []uint8{0xF0}
	values, err := tensor.Read[uint8](out)
	if err != nil {
		t.Fatalf("Read: %v", err)
	}
	for i, v := range expected {
		if values[i] != v {
			t.Fatalf("values[%d] = 0x%02X, want 0x%02X", i, values[i], v)
		}
	}
}

func TestQuantizeInt4ZeroPoint(t *testing.T) {
	// x = 0, scale=1, zp=0 -> q = round(0) = 0.
	// x = 1, scale=1, zp=0 -> q = 1.
	ts, err := tensor.From[float32]([]float32{0.0, 1.0}, 2)
	if err != nil {
		t.Fatalf("tensor.From: %v", err)
	}
	defer ts.Close()

	params := QuantParams{
		Scheme:     SchemePerTensor,
		Scales:     []float64{1.0},
		ZeroPoints: []int64{0},
	}
	out, err := QuantizeInt4(ts, params)
	if err != nil {
		t.Fatalf("QuantizeInt4: %v", err)
	}
	defer out.Close()

	// byte = pack(0, 1) = (8 << 4) | 9 = 0x89.
	expected := []uint8{0x89}
	values, err := tensor.Read[uint8](out)
	if err != nil {
		t.Fatalf("Read: %v", err)
	}
	for i, v := range expected {
		if values[i] != v {
			t.Fatalf("values[%d] = 0x%02X, want 0x%02X", i, values[i], v)
		}
	}

	// Dequantize: [0, 1] * 1.0 = [0, 1].
	back, err := DequantizeInt4(out, params)
	if err != nil {
		t.Fatalf("DequantizeInt4: %v", err)
	}
	defer back.Close()
	bvalues, err := tensor.Read[float32](back)
	if err != nil {
		t.Fatalf("read back: %v", err)
	}
	if bvalues[0] != 0 || bvalues[1] != 1 {
		t.Fatalf("bvalues = [%g, %g], want [0, 1]", bvalues[0], bvalues[1])
	}
}

func TestQuantizeInt4OddElementCount(t *testing.T) {
	// 3 elemen -> 2 bytes, byte kedua hanya high nibble.
	ts, err := tensor.From[float32]([]float32{1.0, 2.0, 3.0}, 3)
	if err != nil {
		t.Fatalf("tensor.From: %v", err)
	}
	defer ts.Close()

	params := QuantParams{
		Scheme:     SchemePerTensor,
		Scales:     []float64{1.0},
		ZeroPoints: []int64{0},
	}
	out, err := QuantizeInt4(ts, params)
	if err != nil {
		t.Fatalf("QuantizeInt4: %v", err)
	}
	defer out.Close()

	// q = [1, 2, 3], byte 0 = pack(1, 2) = (9 << 4) | 10 = 0x9A
	// byte 1 = pack(3, 0) = (11 << 4) | 8 = 0xB8 (low padded with 0)
	expected := []uint8{0x9A, 0xB8}
	values, err := tensor.Read[uint8](out)
	if err != nil {
		t.Fatalf("Read: %v", err)
	}
	for i, v := range expected {
		if values[i] != v {
			t.Fatalf("values[%d] = 0x%02X, want 0x%02X", i, values[i], v)
		}
	}

	// Dequantize mengembalikan 4 elemen (2 bytes * 2, termasuk padding).
	back, err := DequantizeInt4(out, params)
	if err != nil {
		t.Fatalf("DequantizeInt4: %v", err)
	}
	defer back.Close()
	bvalues, err := tensor.Read[float32](back)
	if err != nil {
		t.Fatalf("read back: %v", err)
	}
	if len(bvalues) != 4 {
		t.Fatalf("bvalues length = %d, want 4 (3 real + 1 padding)", len(bvalues))
	}
	// 3 elemen asli: [1, 2, 3], elemen ke-4 adalah padding (0).
	expectedF := []float32{1.0, 2.0, 3.0, 0.0}
	for i, v := range expectedF {
		if bvalues[i] != v {
			t.Fatalf("bvalues[%d] = %g, want %g", i, bvalues[i], v)
		}
	}
}

func TestQuantizeInt4Errors(t *testing.T) {
	ts, err := tensor.From[float32]([]float32{1, 2, 3}, 3)
	if err != nil {
		t.Fatalf("tensor.From: %v", err)
	}
	defer ts.Close()

	// Nil tensor.
	if _, err := QuantizeInt4(nil, QuantParams{Scheme: SchemePerTensor}); err == nil {
		t.Fatal("expected error for nil tensor")
	}
	// Empty scheme.
	if _, err := QuantizeInt4(ts, QuantParams{}); err == nil {
		t.Fatal("expected error for empty scheme")
	}
	// Unsupported dtype (int32).
	intTs, err := tensor.From[int32]([]int32{1, 2, 3}, 3)
	if err != nil {
		t.Fatalf("tensor.From: %v", err)
	}
	defer intTs.Close()
	if _, err := QuantizeInt4(intTs, QuantParams{Scheme: SchemePerTensor, Scales: []float64{1}, ZeroPoints: []int64{0}}); err == nil {
		t.Fatal("expected error for int32 source")
	}
}

func TestDequantizeInt4Errors(t *testing.T) {
	// Nil tensor.
	if _, err := DequantizeInt4(nil, QuantParams{Scheme: SchemePerTensor}); err == nil {
		t.Fatal("expected error for nil tensor")
	}
	// Wrong dtype (float32 instead of uint8).
	floatTs, err := tensor.From[float32]([]float32{1, 2, 3}, 3)
	if err != nil {
		t.Fatalf("tensor.From: %v", err)
	}
	defer floatTs.Close()
	if _, err := DequantizeInt4(floatTs, QuantParams{Scheme: SchemePerTensor, Scales: []float64{1}, ZeroPoints: []int64{0}}); err == nil {
		t.Fatal("expected error for float32 tensor")
	}
}

func TestRoundTripInt4(t *testing.T) {
	// Semua nilai muat dalam int4 dengan skala 0.1 (rentang ±0.7).
	values := []float32{0.1, 0.5, -0.7, 0.7, -0.1, 0.3, -0.3}
	ts, err := tensor.From[float32](values, int64(len(values)))
	if err != nil {
		t.Fatalf("tensor.From: %v", err)
	}
	defer ts.Close()

	params := QuantParams{
		Scheme:     SchemePerTensor,
		Scales:     []float64{0.1},
		ZeroPoints: []int64{0},
	}
	out, err := QuantizeInt4(ts, params)
	if err != nil {
		t.Fatalf("QuantizeInt4: %v", err)
	}
	defer out.Close()

	back, err := DequantizeInt4(out, params)
	if err != nil {
		t.Fatalf("DequantizeInt4: %v", err)
	}
	defer back.Close()

	bvalues, err := tensor.Read[float32](back)
	if err != nil {
		t.Fatalf("read back: %v", err)
	}
	for i, v := range values {
		q := int8(math_round(float64(v) / 0.1))
		expected := float32(float64(q) * 0.1)
		if bvalues[i] != expected {
			t.Fatalf("bvalues[%d] = %g, want %g (q=%d)", i, bvalues[i], expected, q)
		}
	}
}

func math_round(v float64) int8 {
	if v < 0 {
		return int8(-math_round(-v))
	}
	return int8(v + 0.5)
}
