package quantization

import (
	"errors"
	"math"
	"testing"

	"github.com/adhitiad/gotorch/src/dtype"
	"github.com/adhitiad/gotorch/src/errs"
	"github.com/adhitiad/gotorch/src/tensor"
)

func TestFloat32ToFloat16RoundTrip(t *testing.T) {
	values := []float32{0, 1, -1, 0.5, -0.5, 3.75, -3.75, 65504, -65504, math.MaxFloat32}
	for _, v := range values {
		bits := Float32ToFloat16(v)
		back := Float16ToFloat32(bits)
		// FP16 has limited precision; allow small relative error for normal values.
		if v == 0 || math.IsInf(float64(v), 0) || math.IsNaN(float64(v)) {
			if back != v {
				t.Fatalf("Float32ToFloat16(%g) -> %g, want %g", v, back, v)
			}
			continue
		}
		relErr := math.Abs(float64(back-v)) / math.Abs(float64(v))
		// FP16 overflow (e.g. MaxFloat32) produces infinity; acceptable.
		if math.IsInf(float64(back), 0) {
			continue
		}
		if relErr > 1e-2 {
			t.Fatalf("Float32ToFloat16(%g) -> %g, relative error %g too high", v, back, relErr)
		}
	}
}

func TestFloat32ToFloat16SpecialValues(t *testing.T) {
	// Zero.
	if got := Float16ToFloat32(Float32ToFloat16(0)); got != 0 {
		t.Fatalf("zero round trip = %g, want 0", got)
	}
	// Negative zero.
	if got := Float16ToFloat32(Float32ToFloat16(-0)); got != 0 {
		t.Fatalf("negative zero round trip = %g, want 0", got)
	}
	// Infinity overflows to infinity.
	infBits := Float32ToFloat16(float32(math.Inf(1)))
	if Float16ToFloat32(infBits) != float32(math.Inf(1)) {
		t.Fatalf("positive infinity should map to infinity")
	}
	// Max finite float32 overflows to infinity.
	maxBits := Float32ToFloat16(math.MaxFloat32)
	if Float16ToFloat32(maxBits) != float32(math.Inf(1)) {
		t.Fatalf("max float32 should overflow to infinity in float16")
	}
}

func TestFloat32ToBFloat16RoundTrip(t *testing.T) {
	// Koreksi bug-hunt H2: encoder BF16 kini round-to-nearest-even
	// seperti referensi tensor; MaxFloat32 membulat ke +Inf (bukan
	// terpotong ke finite maksimum seperti truncation lama).
	values := []float32{0, 1, -1, 0.5, -0.5, 3.75, -3.75, 65504, -65504}
	for _, v := range values {
		bits := Float32ToBFloat16(v)
		back := BFloat16ToFloat32(bits)
		if v == 0 || math.IsInf(float64(v), 0) || math.IsNaN(float64(v)) {
			if back != v {
				t.Fatalf("Float32ToBFloat16(%g) -> %g, want %g", v, back, v)
			}
			continue
		}
		relErr := math.Abs(float64(back-v)) / math.Abs(float64(v))
		// BF16 keeps same exponent as float32, only loses mantissa precision.
		if relErr > 1e-1 {
			t.Fatalf("Float32ToBFloat16(%g) -> %g, relative error %g too high", v, back, relErr)
		}
	}
	if got := BFloat16ToFloat32(Float32ToBFloat16(math.MaxFloat32)); !math.IsInf(float64(got), 1) {
		t.Fatalf("Float32ToBFloat16(MaxFloat32) -> %g, want +Inf (reference RNE overflow)", got)
	}
}

func TestFloat64Conversions(t *testing.T) {
	// Float64 <-> Float16.
	f64 := 3.75
	bits := Float64ToFloat16(f64)
	back := Float16ToFloat64(bits)
	if back != f64 {
		t.Fatalf("Float64ToFloat16(%g) -> %g, want %g", f64, back, f64)
	}

	// Float64 <-> BFloat16.
	bits2 := Float64ToBFloat16(f64)
	back2 := BFloat16ToFloat64(bits2)
	if back2 != f64 {
		t.Fatalf("Float64ToBFloat16(%g) -> %g, want %g", f64, back2, f64)
	}
}

func TestConvertTensorToFloat16(t *testing.T) {
	ts, err := tensor.From[float32]([]float32{1.5, -2.25, 3.75}, 3)
	if err != nil {
		t.Fatalf("tensor.From: %v", err)
	}
	defer ts.Close()

	out, err := ConvertTensorToFloat16(ts)
	if err != nil {
		t.Fatalf("ConvertTensorToFloat16: %v", err)
	}
	defer out.Close()

	meta, err := out.Metadata()
	if err != nil {
		t.Fatalf("out.Metadata: %v", err)
	}
	if meta.DType() != dtype.Float16 {
		t.Fatalf("out dtype = %s, want float16", meta.DType())
	}

	// Round-trip back.
	back, err := ConvertTensorToFloat32(out)
	if err != nil {
		t.Fatalf("ConvertTensorToFloat32: %v", err)
	}
	defer back.Close()
	values, err := tensor.Read[float32](back)
	if err != nil {
		t.Fatalf("read back: %v", err)
	}
	expected := []float32{1.5, -2.25, 3.75}
	for i, v := range expected {
		if values[i] != v {
			t.Fatalf("values[%d] = %g, want %g", i, values[i], v)
		}
	}
}

func TestConvertTensorToBFloat16(t *testing.T) {
	ts, err := tensor.From[float32]([]float32{1.5, -2.25, 3.75}, 3)
	if err != nil {
		t.Fatalf("tensor.From: %v", err)
	}
	defer ts.Close()

	out, err := ConvertTensorToBFloat16(ts)
	if err != nil {
		t.Fatalf("ConvertTensorToBFloat16: %v", err)
	}
	defer out.Close()

	meta, err := out.Metadata()
	if err != nil {
		t.Fatalf("out.Metadata: %v", err)
	}
	if meta.DType() != dtype.BFloat16 {
		t.Fatalf("out dtype = %s, want bfloat16", meta.DType())
	}
}

func TestConvertTensorUnsupportedSource(t *testing.T) {
	ts, err := tensor.From[float32]([]float32{1, 2, 3}, 3)
	if err != nil {
		t.Fatalf("tensor.From: %v", err)
	}
	defer ts.Close()

	// Int32 tensor cannot be converted to float16.
	intTs, err := tensor.From[int32]([]int32{1, 2, 3}, 3)
	if err != nil {
		t.Fatalf("tensor.From int32: %v", err)
	}
	defer intTs.Close()

	if _, err := ConvertTensorToFloat16(intTs); err == nil {
		t.Fatal("expected error converting int32 to float16")
	} else if !errors.Is(err, errs.ErrUnsupportedDType) {
		t.Fatalf("expected ErrUnsupportedDType, got %v", err)
	}
	if _, err := ConvertTensorToBFloat16(intTs); err == nil {
		t.Fatal("expected error converting int32 to bfloat16")
	} else if !errors.Is(err, errs.ErrUnsupportedDType) {
		t.Fatalf("expected ErrUnsupportedDType, got %v", err)
	}
	if _, err := ConvertTensorToFloat32(intTs); err == nil {
		t.Fatal("expected error converting int32 to float32")
	} else if !errors.Is(err, errs.ErrUnsupportedDType) {
		t.Fatalf("expected ErrUnsupportedDType, got %v", err)
	}
}

func TestConvertTensorNil(t *testing.T) {
	if _, err := ConvertTensorToFloat16(nil); err == nil {
		t.Fatal("expected error for nil tensor")
	}
	if _, err := ConvertTensorToBFloat16(nil); err == nil {
		t.Fatal("expected error for nil tensor")
	}
	if _, err := ConvertTensorToFloat32(nil); err == nil {
		t.Fatal("expected error for nil tensor")
	}
	if _, err := ConvertTensorToFloat64(nil); err == nil {
		t.Fatal("expected error for nil tensor")
	}
}
