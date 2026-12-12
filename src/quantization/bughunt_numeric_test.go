package quantization

import (
	"math"
	"testing"

	"github.com/adhitiad/gotorch/src/tensor"
)

func mustInt8Tensor(t *testing.T, values []int8, dims ...int64) *tensor.Tensor {
	t.Helper()
	tt, err := tensor.From(values, dims...)
	if err != nil {
		t.Fatal(err)
	}
	return tt
}

// Regresi B5: cast skala ke float32 pada QuantizedAdd/Mul overflow
// ke +Inf/underflow ke 0 untuk skala float64 ekstrem yang sah.
func TestQuantizedAddMulExtremeScales(t *testing.T) {
	a := mustInt8Tensor(t, []int8{1}, 1)
	defer a.Close()
	b := mustInt8Tensor(t, []int8{1}, 1)
	defer b.Close()
	paramsA := perTensorParams(1e300)
	paramsB := perTensorParams(1e-300)

	outAdd, err := QuantizedAdd(a, b, paramsA, paramsA)
	if err != nil {
		t.Fatal(err)
	}
	defer outAdd.Close()
	gotAdd, err := tensor.Read[int8](outAdd)
	if err != nil {
		t.Fatal(err)
	}
	// (1e300 + 1e300) / 1e300 = 2
	if gotAdd[0] != 2 {
		t.Fatalf("QuantizedAdd extreme scales = %d, want 2", gotAdd[0])
	}

	outMul, err := QuantizedMul(a, b, paramsA, paramsB)
	if err != nil {
		t.Fatal(err)
	}
	defer outMul.Close()
	gotMul, err := tensor.Read[int8](outMul)
	if err != nil {
		t.Fatal(err)
	}
	// (1*1e300)*(1*1e-300) / (1e300*1e-300) = 1
	if gotMul[0] != 1 {
		t.Fatalf("QuantizedMul extreme scales = %d, want 1", gotMul[0])
	}
}

// Regresi B7: produk skala float32 overflow ke +Inf pada matmul
// terkuantisasi sebelum pembatalan (0 * Inf = NaN).
func TestQuantizedMatMulExtremeScaleProduct(t *testing.T) {
	a := mustInt8Tensor(t, []int8{1, 1}, 1, 2)
	defer a.Close()
	b := mustInt8Tensor(t, []int8{1, -1}, 2, 1)
	defer b.Close()
	params := perTensorParams(1e20)
	out, err := QuantizedMatMul(a, b, params, params)
	if err != nil {
		t.Fatal(err)
	}
	defer out.Close()
	got, err := tensor.Read[float32](out)
	if err != nil {
		t.Fatal(err)
	}
	if got[0] != 0 || math.IsNaN(float64(got[0])) {
		t.Fatalf("QuantizedMatMul extreme scales = %v, want 0 (1e40-1e40)", got[0])
	}
}

// Regresi B6: RoundingPolicy Floor/Ceil diabaikan — semua jalur
// selalu nearest.
func TestQuantizeInt8HonorsRoundingPolicy(t *testing.T) {
	input := mustFloat32TensorBughunt(t, []float32{1.7, -1.2}, 2)
	defer input.Close()

	floorParams := perTensorParams(1)
	floorParams.Rounding = RoundingFloor
	floored, err := QuantizeInt8(input, floorParams)
	if err != nil {
		t.Fatal(err)
	}
	defer floored.Close()
	gotFloor, err := tensor.Read[int8](floored)
	if err != nil {
		t.Fatal(err)
	}
	if gotFloor[0] != 1 || gotFloor[1] != -2 {
		t.Fatalf("floor quantization = %v, want [1 -2]", gotFloor)
	}

	ceilParams := perTensorParams(1)
	ceilParams.Rounding = RoundingCeil
	ceiled, err := QuantizeInt8(input, ceilParams)
	if err != nil {
		t.Fatal(err)
	}
	defer ceiled.Close()
	gotCeil, err := tensor.Read[int8](ceiled)
	if err != nil {
		t.Fatal(err)
	}
	if gotCeil[0] != 2 || gotCeil[1] != -1 {
		t.Fatalf("ceil quantization = %v, want [2 -1]", gotCeil)
	}
}

// Regresi B8: NaN/Inf tidak ditolak konsisten — Int4 menerima NaN
// (saturateRoundToInt64 jatuh ke konversi implementation-defined),
// FP4 membiarkan absmax Inf meracuni seluruh blok.
func TestQuantizeInt4FP4RejectNonFinite(t *testing.T) {
	nanTensor := mustFloat32TensorBughunt(t, []float32{float32(math.NaN())}, 1)
	defer nanTensor.Close()
	if _, err := QuantizeInt4(nanTensor, perTensorParams(1)); err == nil {
		t.Fatal("QuantizeInt4(NaN) succeeded, want rejection")
	}
	infTensor := mustFloat32TensorBughunt(t, []float32{float32(math.Inf(1)), 1}, 2)
	defer infTensor.Close()
	if _, err := QuantizeFP4Blocked(infTensor, 2); err == nil {
		t.Fatal("QuantizeFP4Blocked(+Inf) succeeded, want rejection")
	}
	// Inf untuk Int4 mengikuti semantik Int8: saturasi ke Int4Max
	// (hanya NaN yang ditolak).
	packedInf, err := QuantizeInt4(infTensor, perTensorParams(1))
	if err != nil {
		t.Fatalf("QuantizeInt4(+Inf) err = %v, want saturation consistent with Int8 path", err)
	}
	defer packedInf.Close()
	deq, err := DequantizeInt4(packedInf, perTensorParams(1))
	if err != nil {
		t.Fatal(err)
	}
	defer deq.Close()
	vals, err := tensor.Read[float32](deq)
	if err != nil {
		t.Fatal(err)
	}
	if vals[0] != float32(Int4Max) {
		t.Fatalf("QuantizeInt4(+Inf) dequantized = %v, want saturated %v", vals[0], float32(Int4Max))
	}
}

// Regresi B10: skala subnormal ter-underflow ke 0 pada DoubleQuant
// dan Optim8 (pembagian float32 sebelum guard nol), menelan blok.
func TestDoubleQuantSubnormalBlockPreserved(t *testing.T) {
	tt := mustFloat32TensorBughunt(t, []float32{1e-44, -1e-44}, 2)
	defer tt.Close()
	params, err := DoubleQuantize(tt, 2)
	if err != nil {
		t.Fatal(err)
	}
	back, err := DoubleDequantize(params, 2)
	if err != nil {
		t.Fatal(err)
	}
	defer back.Close()
	got, err := tensor.Read[float32](back)
	if err != nil {
		t.Fatal(err)
	}
	if got[0] == 0 || got[1] == 0 {
		t.Fatalf("DoubleQuant subnormal round trip = %v, want approx ±1e-44 preserved", got)
	}
	if math.Abs(float64(got[0])-1e-44) > 0.2e-44 || math.Abs(float64(got[1])+1e-44) > 0.2e-44 {
		t.Fatalf("DoubleQuant subnormal round trip = %v, want approx [1e-44 -1e-44]", got)
	}

	state, err := QuantizeState([]float32{1e-44, -1e-44}, Optim8StateBlockwise, 2)
	if err != nil {
		t.Fatal(err)
	}
	values, err := state.Dequantize(2)
	if err != nil {
		t.Fatal(err)
	}
	if values[0] == 0 || values[1] == 0 {
		t.Fatalf("Optim8 subnormal round trip = %v, want approx ±1e-44 preserved", values)
	}
}

// Regresi B12: Sum/SumSq mentah overflow untuk nilai ekstrem;
// StdDev menjadi NaN (Inf−Inf) dan Mean menjadi Inf.
func TestCalibrationStatsExtremeValues(t *testing.T) {
	var stats CalibrationStats
	stats.Update(1e200)
	stats.Update(1e200)
	if stats.Mean != 1e200 {
		t.Fatalf("Mean = %v, want 1e200", stats.Mean)
	}
	if sd := stats.StdDev(); sd != 0 {
		t.Fatalf("StdDev of identical huge values = %v, want 0", sd)
	}
	var stats2 CalibrationStats
	stats2.Update(1e308)
	stats2.Update(1e308)
	if stats2.Mean != 1e308 || math.IsInf(stats2.Mean, 0) {
		t.Fatalf("Mean of two 1e308 = %v, want finite 1e308", stats2.Mean)
	}
	if sd := stats2.StdDev(); sd != 0 {
		t.Fatalf("StdDev of two 1e308 = %v, want 0", sd)
	}
	var stats3 CalibrationStats
	stats3.Update(1e200)
	stats3.Update(-1e200)
	if stats3.Mean != 0 {
		t.Fatalf("Mean of ±1e200 = %v, want 0", stats3.Mean)
	}
	if sd := stats3.StdDev(); sd != 1e200 {
		t.Fatalf("StdDev of ±1e200 = %v, want 1e200", sd)
	}
}
