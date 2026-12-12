package quantization

import (
	"math"
	"testing"

	"github.com/adhitiad/gotorch/src/dtype"
	"github.com/adhitiad/gotorch/src/tensor"
)

func mustFloat32TensorBughunt(t *testing.T, values []float32, dims ...int64) *tensor.Tensor {
	t.Helper()
	tt, err := tensor.From(values, dims...)
	if err != nil {
		t.Fatal(err)
	}
	return tt
}

// Regresi B3: reciprocal 1/absmax dalam float32 overflow untuk absmax
// subnormal (1e-40), mengubah elemen positif menjadi kuantil negatif
// dan nol menjadi NaN. Normalisasi harus lewat float64.
func TestNF4SubnormalAbsmaxRoundTrip(t *testing.T) {
	tt := mustFloat32TensorBughunt(t, []float32{1e-40, 0}, 2)
	defer tt.Close()
	quantized, err := QuantizeNF4Blocked(tt, 2)
	if err != nil {
		t.Fatal(err)
	}
	back, err := DequantizeNF4Blocked(quantized)
	if err != nil {
		t.Fatal(err)
	}
	defer back.Close()
	values, err := tensor.Read[float32](back)
	if err != nil {
		t.Fatal(err)
	}
	if math.IsNaN(float64(values[0])) || math.IsNaN(float64(values[1])) {
		t.Fatalf("NF4 subnormal round trip produced NaN: %v", values)
	}
	if values[0] <= 0 {
		t.Fatalf("NF4 subnormal round trip[0] = %v, want positive ~1.118e-40", values[0])
	}
	if !(values[1] < 0 && values[1] > -0.1e-40) {
		t.Fatalf("NF4 subnormal round trip[1] = %v, want small negative ~-0.0396e-40", values[1])
	}
}

func TestFP4SubnormalAbsmaxRoundTrip(t *testing.T) {
	tt := mustFloat32TensorBughunt(t, []float32{1e-40, 0}, 2)
	defer tt.Close()
	quantized, err := QuantizeFP4Blocked(tt, 2)
	if err != nil {
		t.Fatal(err)
	}
	back, err := DequantizeFP4Blocked(quantized)
	if err != nil {
		t.Fatal(err)
	}
	defer back.Close()
	values, err := tensor.Read[float32](back)
	if err != nil {
		t.Fatal(err)
	}
	if math.IsNaN(float64(values[0])) || math.IsNaN(float64(values[1])) {
		t.Fatalf("FP4 subnormal round trip produced NaN: %v", values)
	}
	if values[0] != float32(1e-40) {
		t.Fatalf("FP4 subnormal round trip[0] = %v, want 1e-40 (FP4 value 1 x absmax)", values[0])
	}
	if values[1] != 0 {
		t.Fatalf("FP4 subnormal round trip[1] = %v, want 0", values[1])
	}
}

// Regresi B10: ClampGradients harus men-clamp gradien (sesudah
// unscale), bukan nilai parameter hasil update. Parameter besar
// dengan gradien nol tidak boleh berubah.
func TestMixedPrecisionClampAppliesToGradientNotParameter(t *testing.T) {
	policy := DefaultMixedPrecisionPolicy()
	policy.ClampGradients = true
	exec, err := NewMixedPrecisionExecutor(policy)
	if err != nil {
		t.Fatal(err)
	}
	defer exec.Close()
	if err := exec.RegisterParameter("big", []float32{20000}); err != nil {
		t.Fatal(err)
	}
	if err := exec.Accumulate("big", []float32{0}, 0.1); err != nil {
		t.Fatal(err)
	}
	got, err := exec.GetParameter("big")
	if err != nil {
		t.Fatal(err)
	}
	if got[0] != 20000 {
		t.Fatalf("parameter with zero gradient = %v, want untouched 20000", got[0])
	}
	// Gradien raksasa di-clamp ke 1e4: update = lr * 1e4.
	if err := exec.RegisterParameter("w", []float32{0}); err != nil {
		t.Fatal(err)
	}
	if err := exec.Accumulate("w", []float32{1e6}, 0.1); err != nil {
		t.Fatal(err)
	}
	got, err = exec.GetParameter("w")
	if err != nil {
		t.Fatal(err)
	}
	if got[0] != -1000 {
		t.Fatalf("clamped-gradient update = %v, want -1000 (lr 0.1 x clamped grad 1e4)", got[0])
	}
}

// Regresi B4: (numel+blockSize-1)/blockSize overflow untuk blockSize
// mendekati MaxInt64 dan menghasilkan 0 blok (output nol senyap).
func TestBlockedQuantizeHugeBlockSizeSingleBlock(t *testing.T) {
	tt := mustFloat32TensorBughunt(t, []float32{1, 2, 3, 4}, 4)
	defer tt.Close()

	dq, err := DoubleQuantize(tt, math.MaxInt64)
	if err != nil {
		t.Fatal(err)
	}
	if dq.NumBlocks != 1 {
		t.Fatalf("DoubleQuantize NumBlocks = %d, want 1", dq.NumBlocks)
	}
	nonzero := false
	for _, q := range dq.WeightInt8 {
		if q != 0 {
			nonzero = true
		}
	}
	if !nonzero {
		t.Fatal("DoubleQuantize WeightInt8 all zero with huge block size, want quantized values")
	}

	nf4, err := QuantizeNF4Blocked(tt, math.MaxInt64)
	if err != nil {
		t.Fatal(err)
	}
	if len(nf4.Absmaxes) != 1 {
		t.Fatalf("NF4 Absmaxes len = %d, want 1", len(nf4.Absmaxes))
	}

	fp4, err := QuantizeFP4Blocked(tt, math.MaxInt64)
	if err != nil {
		t.Fatal(err)
	}
	if len(fp4.Absmaxes) != 1 {
		t.Fatalf("FP4 Absmaxes len = %d, want 1", len(fp4.Absmaxes))
	}

	state, err := QuantizeState([]float32{1, 2}, Optim8StateBlockwise, math.MaxInt64)
	if err != nil {
		t.Fatal(err)
	}
	if len(state.BlockAbsmaxes) != 1 {
		t.Fatalf("Optim8 BlockAbsmaxes len = %d, want 1", len(state.BlockAbsmaxes))
	}
	back, err := state.Dequantize(2)
	if err != nil {
		t.Fatal(err)
	}
	if len(back) != 2 || back[1] != 2 {
		t.Fatalf("Optim8 dequantized = %v, want [~1 2]", back)
	}

	params := QuantParams{Scheme: SchemePerBlock, BlockSize: math.MaxInt64}
	if got := params.GroupCount(4); got != 1 {
		t.Fatalf("GroupCount(4) with MaxInt64 block = %d, want 1", got)
	}
}

// Regresi B5: DequantizeWeightBlockwise tidak memvalidasi dimensi;
// m*n overflow yang wrap lolos pemeriksaan panjang lalu panic index.
func TestDequantizeWeightBlockwiseRejectsOverflowDims(t *testing.T) {
	empty, err := tensor.NewTensor(dtype.Int8, 0)
	if err != nil {
		t.Fatal(err)
	}
	defer empty.Close()
	params := BlockWeightQuantParams{
		BlockM:     math.MaxInt64,
		BlockN:     math.MaxInt64,
		Scales:     []float64{1},
		ZeroPoints: []int64{0},
	}
	if _, err := DequantizeWeightBlockwise(empty, 1<<32, 1<<32, params); err == nil {
		t.Fatal("overflowing dimensions must be rejected, got nil error")
	}
	if _, err := DequantizeWeightBlockwise(empty, -1, -1, params); err == nil {
		t.Fatal("negative dimensions must be rejected, got nil error")
	}
}
