package quantization

import (
	"testing"

	"github.com/adhitiad/gotorch/src/tensor"
)

func TestNF4Quantiles(t *testing.T) {
	// 16 quantiles harus diurutkan monotonik naik.
	for i := 1; i < 16; i++ {
		if NF4Quantiles[i] <= NF4Quantiles[i-1] {
			t.Fatalf("NF4Quantiles not monotonic: [%d]=%g, [%d]=%g", i-1, NF4Quantiles[i-1], i, NF4Quantiles[i])
		}
	}
	// Pertama harus -1.0, terakhir harus > 0.
	if NF4Quantiles[0] != -1.0 {
		t.Fatalf("NF4Quantiles[0] = %g, want -1.0", NF4Quantiles[0])
	}
}

func TestNF4NibbleRoundTrip(t *testing.T) {
	for v := uint8(0); v < 16; v++ {
		back := float32ToNF4Nibble(nf4NibbleToFloat32(v))
		if back != v {
			t.Fatalf("NF4 round-trip nibble %d -> %g -> %d", v, nf4NibbleToFloat32(v), back)
		}
	}
}

func TestNF4NearestQuantile(t *testing.T) {
	// Nilai 0 harus mendekati indeks 7 (0.0827957) atau 6 (-0.0395659).
	idx := float32ToNF4Nibble(0)
	if idx != 6 && idx != 7 {
		t.Fatalf("NF4 nearest to 0 = %d, want 6 or 7", idx)
	}
	// Nilai -1 harus menjadi indeks 0.
	if idx := float32ToNF4Nibble(-1); idx != 0 {
		t.Fatalf("NF4 nearest to -1 = %d, want 0", idx)
	}
}

func TestQuantizeDequantizeNF4Blocked(t *testing.T) {
	values := []float32{1.0, -2.0, 3.0, -4.0, 5.0, -6.0, 7.0, -8.0}
	ts, err := tensor.From[float32](values, int64(len(values)))
	if err != nil {
		t.Fatalf("tensor.From: %v", err)
	}
	defer ts.Close()

	blockSize := int64(4)
	nt, err := QuantizeNF4Blocked(ts, blockSize)
	if err != nil {
		t.Fatalf("QuantizeNF4Blocked: %v", err)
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

	// Dekuantisasi.
	out, err := DequantizeNF4Blocked(nt)
	if err != nil {
		t.Fatalf("DequantizeNF4Blocked: %v", err)
	}
	defer out.Close()

	backValues, err := tensor.Read[float32](out)
	if err != nil {
		t.Fatalf("Read: %v", err)
	}
	// Toleransi: NF4 memiliki presisi terbatas, terima error hingga 15%.
	for i, v := range values {
		relErr := math_abs(float64(backValues[i]-v)) / math_abs(float64(v))
		if relErr > 0.15 {
			t.Fatalf("values[%d] = %g, dequantized = %g, relErr = %g", i, v, backValues[i], relErr)
		}
	}
}

func TestQuantizeNF4Tensor(t *testing.T) {
	values := []float32{0.5, -0.5, 1.0, -1.0}
	ts, err := tensor.From[float32](values, int64(len(values)))
	if err != nil {
		t.Fatalf("tensor.From: %v", err)
	}
	defer ts.Close()

	out, err := QuantizeNF4Tensor(ts, 2)
	if err != nil {
		t.Fatalf("QuantizeNF4Tensor: %v", err)
	}
	defer out.Close()

	backValues, err := tensor.Read[float32](out)
	if err != nil {
		t.Fatalf("Read: %v", err)
	}
	for i, v := range values {
		relErr := math_abs(float64(backValues[i]-v)) / math_abs(float64(v))
		if relErr > 0.15 {
			t.Fatalf("values[%d] = %g, round-trip = %g, relErr = %g", i, v, backValues[i], relErr)
		}
	}
}

func TestNF4BlockedTensorNumelAndNumBlocks(t *testing.T) {
	nt := &NF4BlockedTensor{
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

func TestQuantizeNF4BlockedErrors(t *testing.T) {
	ts, err := tensor.From[float32]([]float32{1, 2, 3}, 3)
	if err != nil {
		t.Fatalf("tensor.From: %v", err)
	}
	defer ts.Close()

	// Nil tensor.
	if _, err := QuantizeNF4Blocked(nil, 4); err == nil {
		t.Fatal("expected error for nil tensor")
	}
	// Zero block size.
	if _, err := QuantizeNF4Blocked(ts, 0); err == nil {
		t.Fatal("expected error for zero block size")
	}
	// Negative block size.
	if _, err := QuantizeNF4Blocked(ts, -1); err == nil {
		t.Fatal("expected error for negative block size")
	}
	// Wrong dtype (int32).
	intTs, err := tensor.From[int32]([]int32{1, 2, 3}, 3)
	if err != nil {
		t.Fatalf("tensor.From: %v", err)
	}
	defer intTs.Close()
	if _, err := QuantizeNF4Blocked(intTs, 4); err == nil {
		t.Fatal("expected error for int32 tensor")
	}
}

func TestDequantizeNF4BlockedErrors(t *testing.T) {
	// Nil tensor.
	if _, err := DequantizeNF4Blocked(nil); err == nil {
		t.Fatal("expected error for nil tensor")
	}
	// Zero block size.
	nt := &NF4BlockedTensor{BlockSize: 0}
	if _, err := DequantizeNF4Blocked(nt); err == nil {
		t.Fatal("expected error for zero block size")
	}
}
