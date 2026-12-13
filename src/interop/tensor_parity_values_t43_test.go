package interop

import (
	"slices"
	"testing"

	"github.com/adhitiad/gotorch/src/dtype"
	"github.com/adhitiad/gotorch/src/tensor"
)

// t43NumericValues membaca nilai logis tensor numerik/bool sebagai float64
// untuk perbandingan paritas. Nilai int64/uint64 pada fixture T43 kecil
// sehingga konversi float64 eksak; suite round-trip memakai pemeriksaan
// bertipe terpisah untuk nilai lebar penuh.
func t43NumericValues(t *testing.T, value *tensor.Tensor) []float64 {
	t.Helper()
	meta, err := value.Metadata()
	if err != nil {
		t.Fatalf("tensor metadata: %v", err)
	}
	switch meta.DType() {
	case dtype.Bool:
		vals, err := tensor.Read[bool](value)
		if err != nil {
			t.Fatal(err)
		}
		out := make([]float64, len(vals))
		for i, v := range vals {
			if v {
				out[i] = 1
			}
		}
		return out
	case dtype.Int8:
		vals, err := tensor.Read[int8](value)
		if err != nil {
			t.Fatal(err)
		}
		return t43ToFloat64(vals, func(v int8) float64 { return float64(v) })
	case dtype.Uint8:
		vals, err := tensor.Read[uint8](value)
		if err != nil {
			t.Fatal(err)
		}
		return t43ToFloat64(vals, func(v uint8) float64 { return float64(v) })
	case dtype.Int16:
		vals, err := tensor.Read[int16](value)
		if err != nil {
			t.Fatal(err)
		}
		return t43ToFloat64(vals, func(v int16) float64 { return float64(v) })
	case dtype.Uint16:
		vals, err := tensor.Read[uint16](value)
		if err != nil {
			t.Fatal(err)
		}
		return t43ToFloat64(vals, func(v uint16) float64 { return float64(v) })
	case dtype.Int32:
		vals, err := tensor.Read[int32](value)
		if err != nil {
			t.Fatal(err)
		}
		return t43ToFloat64(vals, func(v int32) float64 { return float64(v) })
	case dtype.Uint32:
		vals, err := tensor.Read[uint32](value)
		if err != nil {
			t.Fatal(err)
		}
		return t43ToFloat64(vals, func(v uint32) float64 { return float64(v) })
	case dtype.Int64:
		vals, err := tensor.Read[int64](value)
		if err != nil {
			t.Fatal(err)
		}
		return t43ToFloat64(vals, func(v int64) float64 { return float64(v) })
	case dtype.Uint64:
		vals, err := tensor.Read[uint64](value)
		if err != nil {
			t.Fatal(err)
		}
		return t43ToFloat64(vals, func(v uint64) float64 { return float64(v) })
	case dtype.Float16:
		vals, err := tensor.Read[tensor.Float16Bits](value)
		if err != nil {
			t.Fatal(err)
		}
		out := make([]float64, len(vals))
		for i, v := range vals {
			out[i] = float64(tensor.Float16BitsToFloat32(v))
		}
		return out
	case dtype.BFloat16:
		vals, err := tensor.Read[tensor.BFloat16Bits](value)
		if err != nil {
			t.Fatal(err)
		}
		out := make([]float64, len(vals))
		for i, v := range vals {
			out[i] = float64(tensor.BFloat16BitsToFloat32(v))
		}
		return out
	case dtype.Float32:
		vals, err := tensor.Read[float32](value)
		if err != nil {
			t.Fatal(err)
		}
		return t43ToFloat64(vals, func(v float32) float64 { return float64(v) })
	case dtype.Float64:
		vals, err := tensor.Read[float64](value)
		if err != nil {
			t.Fatal(err)
		}
		return vals
	default:
		t.Fatalf("dtype %s tidak punya helper nilai numerik T43", meta.DType())
		return nil
	}
}

func t43ToFloat64[T any](values []T, conv func(T) float64) []float64 {
	out := make([]float64, len(values))
	for i, v := range values {
		out[i] = conv(v)
	}
	return out
}

func t43RequireTensorValues(t *testing.T, got *tensor.Tensor, wantDType string, wantShape []int64, want []float64, absTol, relTol float64) {
	t.Helper()
	meta, err := got.Metadata()
	if err != nil {
		t.Fatalf("tensor metadata: %v", err)
	}
	if meta.DType().String() != wantDType {
		t.Fatalf("tensor dtype = %s, want %s", meta.DType(), wantDType)
	}
	if !slices.Equal(meta.Shape().Dims(), wantShape) {
		t.Fatalf("tensor shape = %v, want %v", meta.Shape().Dims(), wantShape)
	}
	values := t43NumericValues(t, got)
	if len(values) != len(want) {
		t.Fatalf("tensor numel = %d, want %d values %v", len(values), len(want), want)
	}
	for i := range want {
		diff := values[i] - want[i]
		if diff < 0 {
			diff = -diff
		}
		limit := absTol + relTol*want[i]
		if want[i] < 0 {
			limit = absTol - relTol*want[i]
		}
		if diff > limit {
			t.Fatalf("tensor value[%d] = %v, want %v (absTol %v relTol %v)", i, values[i], want[i], absTol, relTol)
		}
	}
}
