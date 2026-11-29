package quantization

import (
	"math"
	"testing"

	"github.com/adhitiad/gotorch/src/tensor"
)

func TestFP4E2M1Values(t *testing.T) {
	// Nilai positif harus naik: 0, 0.5, 1, 1.5, 2, 3.
	pos := FP4E2M1Values[:8]
	expected := []float32{0, 0.5, 1, 1.5, 2, 3, float32(math.Inf(1)), float32(math.NaN())}
	for i, v := range expected {
		if math.IsNaN(float64(v)) {
			if !math.IsNaN(float64(pos[i])) {
				t.Fatalf("FP4E2M1Values[%d] should be NaN", i)
			}
		} else if math.IsInf(float64(v), 0) {
			if !math.IsInf(float64(pos[i]), 0) || (v > 0) != (pos[i] > 0) {
				t.Fatalf("FP4E2M1Values[%d] should be %g, got %g", i, v, pos[i])
			}
		} else if pos[i] != v {
			t.Fatalf("FP4E2M1Values[%d] = %g, want %g", i, pos[i], v)
		}
	}
	// Nilai negatif harus negatif dari positif.
	for i := 0; i < 8; i++ {
		if !math.IsNaN(float64(FP4E2M1Values[i])) && !math.IsInf(float64(FP4E2M1Values[i]), 0) {
			if FP4E2M1Values[i+8] != -FP4E2M1Values[i] {
				t.Fatalf("FP4E2M1Values[%d] = %g, want -%g", i+8, FP4E2M1Values[i+8], FP4E2M1Values[i])
			}
		}
	}
}

func TestFP4NibbleRoundTrip(t *testing.T) {
	for v := uint8(0); v < 16; v++ {
		// Nibble 8 adalah -0, yang setara dengan +0 (nibble 0); lewati.
		// NaN/Inf tidak perlu round-trip ke indeks yang sama.
		fval := fp4NibbleToFloat32(v)
		if v == 8 || math.IsNaN(float64(fval)) || math.IsInf(float64(fval), 0) {
			continue
		}
		back := float32ToFP4Nibble(fval)
		if back != v {
			t.Fatalf("FP4 round-trip nibble %d -> %g -> %d", v, fval, back)
		}
	}
}

func TestFP4NearestNibble(t *testing.T) {
	// Nilai 0 harus menjadi indeks 0.
	if idx := float32ToFP4Nibble(0); idx != 0 {
		t.Fatalf("FP4 nearest to 0 = %d, want 0", idx)
	}
	// Nilai 1 harus menjadi indeks 2.
	if idx := float32ToFP4Nibble(1); idx != 2 {
		t.Fatalf("FP4 nearest to 1 = %d, want 2", idx)
	}
	// Nilai 3 harus menjadi indeks 5.
	if idx := float32ToFP4Nibble(3); idx != 5 {
		t.Fatalf("FP4 nearest to 3 = %d, want 5", idx)
	}
	// Nilai negatif -1 harus menjadi indeks 10 (8+2).
	if idx := float32ToFP4Nibble(-1); idx != 10 {
		t.Fatalf("FP4 nearest to -1 = %d, want 10", idx)
	}
}

func TestQuantizeDequantizeFP4Blocked(t *testing.T) {
	values := []float32{1.0, -2.0, 3.0, -1.5, 0.5, -0.5, 2.0, -3.0}
	ts, err := tensor.From[float32](values, int64(len(values)))
	if err != nil {
		t.Fatalf("tensor.From: %v", err)
	}
	defer ts.Close()

	blockSize := int64(4)
	nt, err := QuantizeFP4Blocked(ts, blockSize)
	if err != nil {
		t.Fatalf("QuantizeFP4Blocked: %v", err)
	}
	if nt.BlockSize != blockSize {
		t.Fatalf("BlockSize = %d, want %d", nt.BlockSize, blockSize)
	}
	if nt.NumBlocks() != 2 {
		t.Fatalf("NumBlocks = %d, want 2", nt.NumBlocks())
	}
	if len(nt.Absmaxes) != 2 {
		t.Fatalf("Absmaxes length = %d, want 2", len(nt.Absmaxes))
	}
	if len(nt.Packed) != 4 {
		t.Fatalf("Packed length = %d, want 4 (8 values / 2)", len(nt.Packed))
	}

	out, err := DequantizeFP4Blocked(nt)
	if err != nil {
		t.Fatalf("DequantizeFP4Blocked: %v", err)
	}
	defer out.Close()

	backValues, err := tensor.Read[float32](out)
	if err != nil {
		t.Fatalf("Read: %v", err)
	}
	// FP4 memiliki presisi sangat rendah (hanya 6 nilai non-nol: 0.5,1,1.5,2,3).
	// Terima error hingga 100% karena blockwise absmax dapat membuat nilai kecil
	// di-round ke 0.
	for i, v := range values {
		relErr := math_abs(float64(backValues[i]-v)) / math_abs(float64(v))
		if relErr > 1.0 {
			t.Fatalf("values[%d] = %g, dequantized = %g, relErr = %g", i, v, backValues[i], relErr)
		}
	}
}

func TestQuantizeFP4Tensor(t *testing.T) {
	values := []float32{0.5, -0.5, 1.0, -1.0, 2.0, -2.0, 3.0, -3.0}
	ts, err := tensor.From[float32](values, int64(len(values)))
	if err != nil {
		t.Fatalf("tensor.From: %v", err)
	}
	defer ts.Close()

	out, err := QuantizeFP4Tensor(ts, 4)
	if err != nil {
		t.Fatalf("QuantizeFP4Tensor: %v", err)
	}
	defer out.Close()

	backValues, err := tensor.Read[float32](out)
	if err != nil {
		t.Fatalf("Read: %v", err)
	}
	for i, v := range values {
		relErr := math_abs(float64(backValues[i]-v)) / math_abs(float64(v))
		if relErr > 0.50 {
			t.Fatalf("values[%d] = %g, round-trip = %g, relErr = %g", i, v, backValues[i], relErr)
		}
	}
}

func TestFP4BlockedTensorNumelAndNumBlocks(t *testing.T) {
	nt := &FP4BlockedTensor{
		Dims:      []int64{2, 3, 4},
		BlockSize: 5,
	}
	if nt.Numel() != 24 {
		t.Fatalf("Numel = %d, want 24", nt.Numel())
	}
	if nt.NumBlocks() != 5 {
		t.Fatalf("NumBlocks = %d, want 5 (ceil(24/5))", nt.NumBlocks())
	}
}

func TestQuantizeFP4BlockedErrors(t *testing.T) {
	ts, err := tensor.From[float32]([]float32{1, 2, 3}, 3)
	if err != nil {
		t.Fatalf("tensor.From: %v", err)
	}
	defer ts.Close()

	if _, err := QuantizeFP4Blocked(nil, 4); err == nil {
		t.Fatal("expected error for nil tensor")
	}
	if _, err := QuantizeFP4Blocked(ts, 0); err == nil {
		t.Fatal("expected error for zero block size")
	}
	if _, err := QuantizeFP4Blocked(ts, -1); err == nil {
		t.Fatal("expected error for negative block size")
	}
	intTs, err := tensor.From[int32]([]int32{1, 2, 3}, 3)
	if err != nil {
		t.Fatalf("tensor.From: %v", err)
	}
	defer intTs.Close()
	if _, err := QuantizeFP4Blocked(intTs, 4); err == nil {
		t.Fatal("expected error for int32 tensor")
	}
}

func TestDequantizeFP4BlockedErrors(t *testing.T) {
	if _, err := DequantizeFP4Blocked(nil); err == nil {
		t.Fatal("expected error for nil tensor")
	}
	nt := &FP4BlockedTensor{BlockSize: 0}
	if _, err := DequantizeFP4Blocked(nt); err == nil {
		t.Fatal("expected error for zero block size")
	}
}
