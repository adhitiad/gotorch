package quantization

import (
	"math"
	"testing"

	"github.com/adhitiad/gotorch/src/dtype"
	"github.com/adhitiad/gotorch/src/tensor"
)

func bughuntInt8Tensor(t *testing.T, shape []int64, values []int8) *tensor.Tensor {
	t.Helper()
	tn, err := tensor.NewTensor(dtype.Int8, shape...)
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { _ = tn.Close() })
	if err := tensor.Write(tn, values); err != nil {
		t.Fatal(err)
	}
	return tn
}

// Bug hunt H2: NaN harus tetap NaN (bukan Inf) pada konversi FP16/BF16,
// dan nilai binade normal terkecil 2^-14 harus menjadi normal terkecil
// (bukan nol), subnormal terkecil tidak boleh hilang.
func TestBughuntFP16Conversions(t *testing.T) {
	if got := Float16ToFloat32(Float32ToFloat16(float32(math.NaN()))); !math.IsNaN(float64(got)) {
		t.Fatalf("fp16 NaN roundtrip = %g, want NaN", got)
	}
	if got := BFloat16ToFloat32(Float32ToBFloat16(float32(math.NaN()))); !math.IsNaN(float64(got)) {
		t.Fatalf("bf16 NaN roundtrip = %g, want NaN", got)
	}
	smallestNormal := float32(math.Ldexp(1, -14))
	if got := Float16ToFloat32(Float32ToFloat16(smallestNormal)); got != smallestNormal {
		t.Fatalf("smallest normal fp16 = %g, want %g", got, smallestNormal)
	}
	smallestSubnormal := float32(math.Ldexp(1, -24))
	if got := Float16ToFloat32(Float32ToFloat16(smallestSubnormal)); got != smallestSubnormal {
		t.Fatalf("smallest subnormal fp16 = %g, want %g", got, smallestSubnormal)
	}
	// Cross-check terhadap konversi referensi di paket tensor untuk grid nilai.
	probe := []float32{0, 1, -1, 0.5, 1.5, 0.1, -0.1, 1234.5678, 65504, 70000, 1e-5, 6.1e-5, math.MaxFloat32, float32(math.Inf(1)), float32(math.Inf(-1))}
	for _, v := range probe {
		if got, want := uint16(Float32ToFloat16(v)), uint16(tensor.Float32ToFloat16Bits(v)); got != want {
			t.Fatalf("Float32ToFloat16(%g) = %#04x, tensor reference %#04x", v, got, want)
		}
		if got, want := uint16(Float32ToBFloat16(v)), uint16(tensor.Float32ToBFloat16Bits(v)); got != want {
			t.Fatalf("Float32ToBFloat16(%g) = %#04x, tensor reference %#04x", v, got, want)
		}
	}
}

// Bug hunt H5: QuantizedMatMul dengan skala per_channel lebih pendek
// dari jumlah channel harus error, bukan panic indeks.
func TestBughuntQuantizedMatMulShortScalesRejected(t *testing.T) {
	a := bughuntInt8Tensor(t, []int64{2, 2}, []int8{1, 2, 3, 4})
	b := bughuntInt8Tensor(t, []int64{2, 2}, []int8{1, 0, 0, 1})
	short := QuantParams{
		Scheme:     SchemePerChannel,
		Scales:     []float64{0.5},
		ZeroPoints: []int64{0},
		Rounding:   RoundingNearest,
	}
	if _, err := QuantizedMatMul(a, b, short, perTensorParams(0.5)); err == nil {
		t.Fatal("short per-channel scales for A accepted, want error")
	}
	if _, err := QuantizedMatMul(a, b, perTensorParams(0.5), short); err == nil {
		t.Fatal("short per-channel scales for B accepted, want error")
	}
	// SchemeNone juga ditolak (sebelumnya: skala default 1.0 diam-diam).
	none := QuantParams{Scheme: SchemeNone, Rounding: RoundingNearest}
	if _, err := QuantizedMatMul(a, b, none, perTensorParams(0.5)); err == nil {
		t.Fatal("SchemeNone matmul accepted, want error")
	}
}

// Bug hunt H6: QuantizedAdd/Mul dengan SchemeNone harus error, bukan
// panic pada Scales[0] kosong.
func TestBughuntQuantizedAddMulSchemeNoneRejected(t *testing.T) {
	a := bughuntInt8Tensor(t, []int64{2}, []int8{1, 2})
	b := bughuntInt8Tensor(t, []int64{2}, []int8{3, 4})
	none := QuantParams{Scheme: SchemeNone, Rounding: RoundingNearest}
	if _, err := QuantizedAdd(a, b, none, none); err == nil {
		t.Fatal("QuantizedAdd SchemeNone accepted, want error")
	}
	if _, err := QuantizedMul(a, b, none, none); err == nil {
		t.Fatal("QuantizedMul SchemeNone accepted, want error")
	}
}

// Bug hunt H7: round-trip QuantizeInt4 -> DequantizeInt4 per_channel
// 1-D harus berhasil; sebelumnya dims packed (bytes) diteruskan ke
// helper sehingga hitungan channel selalu salah.
func TestBughuntInt4PerChannelRoundTrip(t *testing.T) {
	ts, err := tensor.From[float32]([]float32{1.0, -2.0, 3.0, -4.0}, 4)
	if err != nil {
		t.Fatal(err)
	}
	defer ts.Close()
	params := QuantParams{
		Scheme:     SchemePerChannel,
		Axis:       0,
		Scales:     []float64{0.5, 0.5, 0.5, 0.5},
		ZeroPoints: []int64{0, 0, 0, 0},
		Rounding:   RoundingNearest,
	}
	packed, err := QuantizeInt4(ts, params)
	if err != nil {
		t.Fatalf("QuantizeInt4 per_channel: %v", err)
	}
	defer packed.Close()
	back, err := DequantizeInt4(packed, params)
	if err != nil {
		t.Fatalf("DequantizeInt4 per_channel roundtrip: %v", err)
	}
	defer back.Close()
	values, err := tensor.Read[float32](back)
	if err != nil {
		t.Fatal(err)
	}
	want := []float32{1.0, -2.0, 3.0, -4.0}
	for i := range want {
		if values[i] != want[i] {
			t.Fatalf("roundtrip[%d] = %g, want %g (all=%v)", i, values[i], want[i], values)
		}
	}
}

// Bug hunt H8: Percentile endpoint harus memakai nilai tersortir
// (bukan urutan observasi mentah), dan NaN percentile tidak boleh
// mengembalikan nilai tak terurut.
func TestBughuntPercentileEndpointsSortedAndNaN(t *testing.T) {
	stats := &CalibrationStats{}
	for _, v := range []float64{9, 1, 5} {
		stats.Update(v)
	}
	if got := stats.Percentile(0); got != 1 {
		t.Fatalf("Percentile(0) = %g, want sorted min 1", got)
	}
	if got := stats.Percentile(100); got != 9 {
		t.Fatalf("Percentile(100) = %g, want sorted max 9", got)
	}
	if got := stats.Percentile(math.NaN()); got != 1 {
		t.Fatalf("Percentile(NaN) = %g, want sorted min 1", got)
	}
	if got := stats.Percentile(-5); got != 1 {
		t.Fatalf("Percentile(-5) = %g, want 1", got)
	}
}

// Bug hunt H9: ApplyQuantization pada executor ber-ParamDtype float16
// harus berhasil lewat konversi dtype eksplisit (sebelumnya memakai
// tensor.Write []float32 mentah yang gagal setelah master ter-mutasi).
func TestBughuntMixedPrecisionApplyQuantizationFloat16(t *testing.T) {
	policy := DefaultMixedPrecisionPolicy()
	policy.ParamDtype = dtype.Float16
	policy.ComputeDtype = dtype.Float16
	policy.QuantScheme = SchemePerTensor
	qp := QuantParams{Scheme: SchemePerTensor, Scales: []float64{0.5}, ZeroPoints: []int64{0}, Rounding: RoundingNearest}
	policy.QuantParams = &qp
	executor, err := NewMixedPrecisionExecutor(policy)
	if err != nil {
		t.Fatal(err)
	}
	defer executor.Close()
	if err := executor.RegisterParameter("w", []float32{1.0, -2.0, 3.0}); err != nil {
		t.Fatal(err)
	}
	if err := executor.ApplyQuantization(); err != nil {
		t.Fatalf("ApplyQuantization float16: %v", err)
	}
	got, err := executor.GetParameter("w")
	if err != nil {
		t.Fatal(err)
	}
	want := []float32{1.0, -2.0, 3.0}
	for i := range want {
		if got[i] != want[i] {
			t.Fatalf("after quantization got[%d]=%g want %g (all=%v)", i, got[i], want[i], got)
		}
	}
}

// Bug hunt H10 (quantization side): skala NaN/Inf ditolak Validate.
func TestBughuntQuantParamsRejectNonFiniteScales(t *testing.T) {
	for _, scale := range []float64{math.NaN(), math.Inf(1)} {
		p := QuantParams{Scheme: SchemePerTensor, Scales: []float64{scale}, ZeroPoints: []int64{0}}
		if err := p.Validate(); err == nil {
			t.Fatalf("per_tensor scale %g accepted, want error", scale)
		}
		pc := QuantParams{Scheme: SchemePerChannel, Scales: []float64{scale}, ZeroPoints: []int64{0}}
		if err := pc.Validate(); err == nil {
			t.Fatalf("per_channel scale %g accepted, want error", scale)
		}
	}
	bw := BlockWeightQuantParams{BlockM: 1, BlockN: 1, Scales: []float64{math.NaN()}, ZeroPoints: []int64{0}}
	if err := bw.Validate(1, 1); err == nil {
		t.Fatal("blockwise NaN scale accepted, want error")
	}
}

// Bug hunt H4: hitungan blok tidak overflow pada dimensi ekstrem.
func TestBughuntBlockCountsNoOverflow(t *testing.T) {
	p := BlockWeightQuantParams{BlockM: 1, BlockN: 1}
	if got := p.NumBlocksM(math.MaxInt64); got != math.MaxInt64 {
		t.Fatalf("NumBlocksM(MaxInt64) = %d, want MaxInt64", got)
	}
	if got := p.TotalBlocks(math.MaxInt64, math.MaxInt64); got != math.MaxInt64 {
		t.Fatalf("TotalBlocks(Max,Max) = %d, want saturated MaxInt64", got)
	}
	if _, err := QuantizeWeightBlockwise(make([]float32, 4), math.MaxInt64, 2, p); err == nil {
		t.Fatal("QuantizeWeightBlockwise overflowing m*n accepted, want error")
	}
}
