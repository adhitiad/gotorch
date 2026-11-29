package quantization

import (
	"math"
	"testing"

	"github.com/adhitiad/gotorch/src/dtype"
	"github.com/adhitiad/gotorch/src/tensor"
)

// TestQuantizeInt8Accuracy menguji bahwa kuantisasi/dekuantisasi int8
// mempertahankan akurasi dalam toleransi yang terdocumentasi.
func TestQuantizeInt8Accuracy(t *testing.T) {
	values := []float32{0.001, 0.01, 0.1, 0.5, 1.0, -0.5, -1.0, 2.75, -3.25, 10.0, -10.0, 100.0, -100.0}
	ts, err := tensor.From[float32](values, int64(len(values)))
	if err != nil {
		t.Fatalf("tensor.From: %v", err)
	}
	defer ts.Close()

	// Skala dipilih sehingga semua nilai muat dalam int8 [-128, 127].
	maxAbs := float32(0)
	for _, v := range values {
		if abs32(v) > maxAbs {
			maxAbs = abs32(v)
		}
	}
	scale := float64(maxAbs) / 127.0

	params := QuantParams{
		Scheme:     SchemePerTensor,
		Scales:     []float64{scale},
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
	// Toleransi relatif 1% untuk kuantisasi int8.
	for i, v := range values {
		q := int8(math.Round(float64(v) / scale))
		expected := float32(float64(q) * scale)
		relErr := abs32(bvalues[i]-expected) / abs32(expected)
		if relErr > 0.01 {
			t.Fatalf("values[%d] = %g, dequantized = %g, expected = %g, relErr = %g",
				i, v, bvalues[i], expected, relErr)
		}
	}
}

// TestQuantizeInt8Saturation menguji bahwa nilai di luar rentang int8
// diclamp ke batas tanpa overflow.
func TestQuantizeInt8Saturation(t *testing.T) {
	ts, err := tensor.From[float32]([]float32{1000.0, -1000.0, 1e6, -1e6}, 4)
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
		t.Fatalf("Read: %v", err)
	}
	// Semua nilai harus diclamp ke [-128, 127].
	for i, v := range qvalues {
		if v < Int8Min || v > Int8Max {
			t.Fatalf("qvalues[%d] = %d, out of int8 range", i, v)
		}
	}
	// Nilai positif besar harus menjadi 127, negatif besar harus -128.
	if qvalues[0] != 127 || qvalues[1] != -128 {
		t.Fatalf("saturation failed: [%d, %d, %d, %d]", qvalues[0], qvalues[1], qvalues[2], qvalues[3])
	}
	if qvalues[2] != 127 || qvalues[3] != -128 {
		t.Fatalf("saturation failed for large values: [%d, %d, %d, %d]", qvalues[0], qvalues[1], qvalues[2], qvalues[3])
	}
}

// TestQuantizeInt8Overflow menguji bahwa skala yang terlalu kecil tidak
// menyebabkan overflow gradien/nilai saat dekuantisasi.
func TestQuantizeInt8Overflow(t *testing.T) {
	ts, err := tensor.From[float32]([]float32{0.001, -0.002, 0.003}, 3)
	if err != nil {
		t.Fatalf("tensor.From: %v", err)
	}
	defer ts.Close()

	// Skala sangat kecil: 0.001 / 127 ≈ 7.87e-6. Nilai 0.001 -> q = 127 (clamped).
	params := QuantParams{
		Scheme:     SchemePerTensor,
		Scales:     []float64{0.001 / 127.0},
		ZeroPoints: []int64{0},
	}
	out, err := QuantizeInt8(ts, params)
	if err != nil {
		t.Fatalf("QuantizeInt8: %v", err)
	}
	defer out.Close()

	qvalues, err := tensor.Read[int8](out)
	if err != nil {
		t.Fatalf("Read: %v", err)
	}
	// Semua nilai positif kecil clamp ke 127, negatif clamp ke -128.
	if qvalues[0] != 127 || qvalues[1] != -128 || qvalues[2] != 127 {
		t.Fatalf("overflow clamping failed: [%d, %d, %d]", qvalues[0], qvalues[1], qvalues[2])
	}

	// Dekuantisasi harus menghasilkan nilai dalam rentang yang wajar
	// (tidak NaN/Inf).
	back, err := DequantizeInt8(out, params)
	if err != nil {
		t.Fatalf("DequantizeInt8: %v", err)
	}
	defer back.Close()
	bvalues, err := tensor.Read[float32](back)
	if err != nil {
		t.Fatalf("read back: %v", err)
	}
	for i, v := range bvalues {
		if math_IsNaN(float64(v)) || math_IsInf(float64(v)) {
			t.Fatalf("bvalues[%d] = %g, not a finite value", i, v)
		}
	}
}

// TestMixedPrecisionExecutorAccuracy menguji bahwa accumulator float32
// mempertahankan akurasi saat parameter disimpan di float16.
func TestMixedPrecisionExecutorAccuracy(t *testing.T) {
	policy := DefaultMixedPrecisionPolicy()
	policy.ParamDtype = dtype.Float16
	policy.ComputeDtype = dtype.Float16
	policy.AccumDtype = AccumulateFloat32

	exec, err := NewMixedPrecisionExecutor(policy)
	if err != nil {
		t.Fatalf("NewMixedPrecisionExecutor: %v", err)
	}
	defer exec.Close()

	values := []float32{1.5, -2.25, 3.75, -0.5, 0.125}
	if err := exec.RegisterParameter("w", values); err != nil {
		t.Fatalf("RegisterParameter: %v", err)
	}

	// Gradien kecil, akumulasi harus tidak kehilangan presisi yang signifikan.
	grad := []float32{0.001, -0.002, 0.003, -0.004, 0.005}
	if err := exec.Accumulate("w", grad, 0.01); err != nil {
		t.Fatalf("Accumulate: %v", err)
	}

	got, err := exec.GetParameter("w")
	if err != nil {
		t.Fatalf("GetParameter: %v", err)
	}
	// w_new = w - lr * grad (tanpa loss scale, lr=0.01).
	expected := []float32{1.49999, -2.24998, 3.74997, -0.49996, 0.124995}
	for i, v := range expected {
		if abs32(got[i]-v) > 1e-4 {
			t.Fatalf("got[%d] = %g, want ~%g", i, got[i], v)
		}
	}
}

// TestMixedPrecisionExecutorLossScale menguji bahwa LossScale
// mengubah pembaruan parameter secara proporsional.
func TestMixedPrecisionExecutorLossScale(t *testing.T) {
	policy := DefaultMixedPrecisionPolicy()
	policy.LossScale = 65504.0 // skala float16 maksimum

	exec, err := NewMixedPrecisionExecutor(policy)
	if err != nil {
		t.Fatalf("NewMixedPrecisionExecutor: %v", err)
	}
	defer exec.Close()

	values := []float32{1.0, 2.0, 3.0}
	if err := exec.RegisterParameter("w", values); err != nil {
		t.Fatalf("RegisterParameter: %v", err)
	}

	grad := []float32{1.0, 1.0, 1.0}
	if err := exec.Accumulate("w", grad, 0.01); err != nil {
		t.Fatalf("Accumulate: %v", err)
	}

	got, err := exec.GetParameter("w")
	if err != nil {
		t.Fatalf("GetParameter: %v", err)
	}
	// w_new = w - lr * grad / lossScale. Untuk w=[1,2,3], grad=[1,1,1],
	// lr=0.01, lossScale=65504: w_new[i] = w[i] - 0.01/65504.
	delta := float32(0.01 / 65504.0)
	expected := []float32{1.0 - delta, 2.0 - delta, 3.0 - delta}
	for i, v := range got {
		if abs32(v-expected[i]) > 1e-6 {
			t.Fatalf("got[%d] = %g, want ~%g", i, v, expected[i])
		}
	}
}

// TestMixedPrecisionExecutorClampGradients menguji clipping gradien.
func TestMixedPrecisionExecutorClampGradients(t *testing.T) {
	policy := DefaultMixedPrecisionPolicy()
	policy.ClampGradients = true

	exec, err := NewMixedPrecisionExecutor(policy)
	if err != nil {
		t.Fatalf("NewMixedPrecisionExecutor: %v", err)
	}
	defer exec.Close()

	values := []float32{0.0, 0.0}
	if err := exec.RegisterParameter("w", values); err != nil {
		t.Fatalf("RegisterParameter: %v", err)
	}

	// Gradien besar harus dicapkan.
	grad := []float32{1e6, -1e6}
	if err := exec.Accumulate("w", grad, 1.0); err != nil {
		t.Fatalf("Accumulate: %v", err)
	}

	got, err := exec.GetParameter("w")
	if err != nil {
		t.Fatalf("GetParameter: %v", err)
	}
	if got[0] > 1e4 || got[1] < -1e4 {
		t.Fatalf("gradient clipping failed: [%g, %g]", got[0], got[1])
	}
}

// Helper absolut float32.
func abs32(v float32) float32 {
	if v < 0 {
		return -v
	}
	return v
}

// Helper cek NaN float64.
func math_IsNaN(v float64) bool {
	return v != v
}

// Helper cek Inf float64.
func math_IsInf(v float64) bool {
	return v == 1e+308 || v == -1e+308 || math_abs(v) > 1e+300
}
