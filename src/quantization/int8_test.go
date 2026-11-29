package quantization

import (
	"math"
	"testing"

	"github.com/adhitiad/gotorch/src/dtype"
	"github.com/adhitiad/gotorch/src/tensor"
)

func TestQuantizeInt8PerTensor(t *testing.T) {
	ts, err := tensor.From[float32]([]float32{1.0, -2.0, 3.0, -4.0, 5.0}, 5)
	if err != nil {
		t.Fatalf("tensor.From: %v", err)
	}
	defer ts.Close()

	params := QuantParams{
		Scheme:     SchemePerTensor,
		Scales:     []float64{0.1},
		ZeroPoints: []int64{0},
		Rounding:   RoundingNearest,
	}

	out, err := QuantizeInt8(ts, params)
	if err != nil {
		t.Fatalf("QuantizeInt8: %v", err)
	}
	defer out.Close()

	meta, err := out.Metadata()
	if err != nil {
		t.Fatalf("out.Metadata: %v", err)
	}
	if meta.DType() != dtype.Int8 {
		t.Fatalf("out dtype = %s, want int8", meta.DType())
	}

	qvalues, err := tensor.Read[int8](out)
	if err != nil {
		t.Fatalf("read qvalues: %v", err)
	}
	// q = round(x / 0.1)
	expected := []int8{10, -20, 30, -40, 50}
	for i, v := range expected {
		if qvalues[i] != v {
			t.Fatalf("qvalues[%d] = %d, want %d", i, qvalues[i], v)
		}
	}

	// Dequantize kembali.
	back, err := DequantizeInt8(out, params)
	if err != nil {
		t.Fatalf("DequantizeInt8: %v", err)
	}
	defer back.Close()
	bvalues, err := tensor.Read[float32](back)
	if err != nil {
		t.Fatalf("read back: %v", err)
	}
	for i, v := range []float32{1.0, -2.0, 3.0, -4.0, 5.0} {
		if bvalues[i] != v {
			t.Fatalf("bvalues[%d] = %g, want %g", i, bvalues[i], v)
		}
	}
}

func TestQuantizeInt8Clamping(t *testing.T) {
	// Nilai 200.0 dengan skala 1.0 -> q = 200, clamp ke 127.
	ts, err := tensor.From[float32]([]float32{200.0, -200.0}, 2)
	if err != nil {
		t.Fatalf("tensor.From: %v", err)
	}
	defer ts.Close()

	params := QuantParams{
		Scheme:     SchemePerTensor,
		Scales:     []float64{1.0},
		ZeroPoints: []int64{0},
	}
	out, err := QuantizeInt8(ts, params)
	if err != nil {
		t.Fatalf("QuantizeInt8: %v", err)
	}
	defer out.Close()

	qvalues, err := tensor.Read[int8](out)
	if err != nil {
		t.Fatalf("read qvalues: %v", err)
	}
	if qvalues[0] != 127 {
		t.Fatalf("qvalues[0] = %d, want 127 (clamped)", qvalues[0])
	}
	if qvalues[1] != -128 {
		t.Fatalf("qvalues[1] = %d, want -128 (clamped)", qvalues[1])
	}
}

func TestQuantizeInt8ZeroPoint(t *testing.T) {
	// x = 0, scale=1, zp=5 -> q = round(0/1 + 5) = 5.
	ts, err := tensor.From[float32]([]float32{0.0}, 1)
	if err != nil {
		t.Fatalf("tensor.From: %v", err)
	}
	defer ts.Close()

	params := QuantParams{
		Scheme:     SchemePerTensor,
		Scales:     []float64{1.0},
		ZeroPoints: []int64{5},
	}
	out, err := QuantizeInt8(ts, params)
	if err != nil {
		t.Fatalf("QuantizeInt8: %v", err)
	}
	defer out.Close()

	qvalues, err := tensor.Read[int8](out)
	if err != nil {
		t.Fatalf("read qvalues: %v", err)
	}
	if qvalues[0] != 5 {
		t.Fatalf("qvalues[0] = %d, want 5", qvalues[0])
	}

	// Dequantize: x = (5 - 5) * 1 = 0.
	back, err := DequantizeInt8(out, params)
	if err != nil {
		t.Fatalf("DequantizeInt8: %v", err)
	}
	defer back.Close()
	bvalues, err := tensor.Read[float32](back)
	if err != nil {
		t.Fatalf("read back: %v", err)
	}
	if bvalues[0] != 0 {
		t.Fatalf("bvalues[0] = %g, want 0", bvalues[0])
	}
}

func TestQuantizeInt8PerChannel(t *testing.T) {
	// 2x3 tensor, axis=0 (2 channels, masing-masing 3 elemen).
	// channel 0: skala 0.1, channel 1: skala 0.2
	ts, err := tensor.NewTensor(dtype.Float32, int64(2), int64(3))
	if err != nil {
		t.Fatalf("NewTensor: %v", err)
	}
	if err := tensor.Write(ts, []float32{
		1.0, 2.0, 3.0, // channel 0
		4.0, 5.0, 6.0, // channel 1
	}); err != nil {
		ts.Close()
		t.Fatalf("Write: %v", err)
	}
	defer ts.Close()

	params := QuantParams{
		Scheme:     SchemePerChannel,
		Scales:     []float64{0.1, 0.2},
		ZeroPoints: []int64{0, 0},
		Axis:       0,
	}
	out, err := QuantizeInt8(ts, params)
	if err != nil {
		t.Fatalf("QuantizeInt8: %v", err)
	}
	defer out.Close()

	qvalues, err := tensor.Read[int8](out)
	if err != nil {
		t.Fatalf("read qvalues: %v", err)
	}
	// channel 0: [10, 20, 30], channel 1: [20, 25, 30]
	expected := []int8{10, 20, 30, 20, 25, 30}
	for i, v := range expected {
		if qvalues[i] != v {
			t.Fatalf("qvalues[%d] = %d, want %d", i, qvalues[i], v)
		}
	}
}

func TestQuantizeInt8PerBlock(t *testing.T) {
	ts, err := tensor.From[float32]([]float32{1.0, 2.0, 3.0, 4.0, 5.0}, 5)
	if err != nil {
		t.Fatalf("tensor.From: %v", err)
	}
	defer ts.Close()

	// blockSize=2: blok 0=[1,2] skala 0.1, blok 1=[3,4] skala 0.2, blok 2=[5] skala 0.1
	params := QuantParams{
		Scheme:     SchemePerBlock,
		Scales:     []float64{0.1, 0.2, 0.1},
		ZeroPoints: []int64{0, 0, 0},
		BlockSize:  2,
	}
	out, err := QuantizeInt8(ts, params)
	if err != nil {
		t.Fatalf("QuantizeInt8: %v", err)
	}
	defer out.Close()

	qvalues, err := tensor.Read[int8](out)
	if err != nil {
		t.Fatalf("read qvalues: %v", err)
	}
	expected := []int8{10, 20, 15, 20, 50}
	for i, v := range expected {
		if qvalues[i] != v {
			t.Fatalf("qvalues[%d] = %d, want %d", i, qvalues[i], v)
		}
	}
}

func TestQuantizeInt8Float64(t *testing.T) {
	ts, err := tensor.From[float64]([]float64{1.5, -2.5, 3.5}, 3)
	if err != nil {
		t.Fatalf("tensor.From: %v", err)
	}
	defer ts.Close()

	params := QuantParams{
		Scheme:     SchemePerTensor,
		Scales:     []float64{0.5},
		ZeroPoints: []int64{0},
	}
	out, err := QuantizeInt8(ts, params)
	if err != nil {
		t.Fatalf("QuantizeInt8: %v", err)
	}
	defer out.Close()

	qvalues, err := tensor.Read[int8](out)
	if err != nil {
		t.Fatalf("read qvalues: %v", err)
	}
	// q = round(x / 0.5): [3, -5, 7]
	expected := []int8{3, -5, 7}
	for i, v := range expected {
		if qvalues[i] != v {
			t.Fatalf("qvalues[%d] = %d, want %d", i, qvalues[i], v)
		}
	}
}

func TestQuantizeInt8Errors(t *testing.T) {
	ts, err := tensor.From[float32]([]float32{1, 2, 3}, 3)
	if err != nil {
		t.Fatalf("tensor.From: %v", err)
	}
	defer ts.Close()

	// Nil tensor.
	if _, err := QuantizeInt8(nil, QuantParams{Scheme: SchemePerTensor}); err == nil {
		t.Fatal("expected error for nil tensor")
	}
	// Nil params scheme.
	if _, err := QuantizeInt8(ts, QuantParams{}); err == nil {
		t.Fatal("expected error for empty scheme")
	}
	// Unsupported dtype (int32).
	intTs, err := tensor.From[int32]([]int32{1, 2, 3}, 3)
	if err != nil {
		t.Fatalf("tensor.From: %v", err)
	}
	defer intTs.Close()
	if _, err := QuantizeInt8(intTs, QuantParams{Scheme: SchemePerTensor, Scales: []float64{1}, ZeroPoints: []int64{0}}); err == nil {
		t.Fatal("expected error for int32 source")
	}
}

func TestDequantizeInt8Errors(t *testing.T) {
	// Nil tensor.
	if _, err := DequantizeInt8(nil, QuantParams{Scheme: SchemePerTensor}); err == nil {
		t.Fatal("expected error for nil tensor")
	}
	// Wrong dtype (float32 instead of int8).
	floatTs, err := tensor.From[float32]([]float32{1, 2, 3}, 3)
	if err != nil {
		t.Fatalf("tensor.From: %v", err)
	}
	defer floatTs.Close()
	if _, err := DequantizeInt8(floatTs, QuantParams{Scheme: SchemePerTensor, Scales: []float64{1}, ZeroPoints: []int64{0}}); err == nil {
		t.Fatal("expected error for float32 tensor")
	}
}

func TestRoundTripAccuracy(t *testing.T) {
	// Semua nilai muat dalam int8 dengan skala 0.01 (rentang ±1.27).
	values := []float32{0.1, 0.5, 1.0, -1.27, 1.27, -0.5, 0.33, -0.33}
	ts, err := tensor.From[float32](values, int64(len(values)))
	if err != nil {
		t.Fatalf("tensor.From: %v", err)
	}
	defer ts.Close()

	params := QuantParams{
		Scheme:     SchemePerTensor,
		Scales:     []float64{0.01},
		ZeroPoints: []int64{0},
	}
	out, err := QuantizeInt8(ts, params)
	if err != nil {
		t.Fatalf("QuantizeInt8: %v", err)
	}
	defer out.Close()

	back, err := DequantizeInt8(out, params)
	if err != nil {
		t.Fatalf("DequantizeInt8: %v", err)
	}
	defer back.Close()

	bvalues, err := tensor.Read[float32](back)
	if err != nil {
		t.Fatalf("read back: %v", err)
	}
	for i, v := range values {
		q := int8(math.Round(float64(v) / 0.01))
		expected := float32(float64(q) * 0.01)
		if bvalues[i] != expected {
			t.Fatalf("bvalues[%d] = %g, want %g (q=%d)", i, bvalues[i], expected, q)
		}
	}
}
