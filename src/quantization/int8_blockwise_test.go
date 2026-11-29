package quantization

import (
	"math"
	"testing"

	"github.com/adhitiad/gotorch/src/dtype"
	"github.com/adhitiad/gotorch/src/tensor"
)

func tensorTypeInt8() dtype.DType { return dtype.Int8 }

func tensorTypeFloat32() dtype.DType { return dtype.Float32 }

func TestBlockWeightQuantParamsValidate(t *testing.T) {
	p := BlockWeightQuantParams{BlockM: 16, BlockN: 16, Scales: []float64{1.0}, ZeroPoints: []int64{0}}
	if err := p.Validate(16, 16); err != nil {
		t.Fatalf("Validate: %v", err)
	}

	// Zero blockM.
	p2 := BlockWeightQuantParams{BlockM: 0, BlockN: 16, Scales: []float64{1.0}, ZeroPoints: []int64{0}}
	if err := p2.Validate(16, 16); err == nil {
		t.Fatal("expected error for zero blockM")
	}

	// Wrong number of scales.
	p3 := BlockWeightQuantParams{BlockM: 16, BlockN: 16, Scales: []float64{1.0, 2.0}, ZeroPoints: []int64{0, 0}}
	if err := p3.Validate(16, 16); err == nil {
		t.Fatal("expected error for wrong number of scales")
	}

	// Zero scale.
	p4 := BlockWeightQuantParams{BlockM: 16, BlockN: 16, Scales: []float64{0.0}, ZeroPoints: []int64{0}}
	if err := p4.Validate(16, 16); err == nil {
		t.Fatal("expected error for zero scale")
	}

	// NumBlocks.
	p5 := BlockWeightQuantParams{BlockM: 4, BlockN: 4}
	if got := p5.NumBlocksM(16); got != 4 {
		t.Fatalf("NumBlocksM(16) = %d, want 4", got)
	}
	if got := p5.NumBlocksN(20); got != 5 {
		t.Fatalf("NumBlocksN(20) = %d, want 5", got)
	}
	if got := p5.TotalBlocks(16, 20); got != 20 {
		t.Fatalf("TotalBlocks(16,20) = %d, want 20", got)
	}
}

func TestQuantizeWeightBlockwise(t *testing.T) {
	// Matriks 4x4, block 2x2 => 4 block.
	m, n := int64(4), int64(4)
	matrix := []float32{
		1.0, 2.0, 3.0, 4.0,
		5.0, 6.0, 7.0, 8.0,
		9.0, 10.0, 11.0, 12.0,
		13.0, 14.0, 15.0, 16.0,
	}
	params := BlockWeightQuantParams{
		BlockM:     2,
		BlockN:     2,
		Scales:     []float64{1.0, 1.0, 1.0, 1.0},
		ZeroPoints: []int64{0, 0, 0, 0},
	}
	out, err := QuantizeWeightBlockwise(matrix, m, n, params)
	if err != nil {
		t.Fatalf("QuantizeWeightBlockwise: %v", err)
	}
	defer out.Close()

	qvalues, err := tensor.Read[int8](out)
	if err != nil {
		t.Fatalf("Read: %v", err)
	}
	// Semua nilaiそのまま karena skala=1, zp=0.
	expected := []int8{1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16}
	for i, v := range expected {
		if qvalues[i] != v {
			t.Fatalf("qvalues[%d] = %d, want %d", i, qvalues[i], v)
		}
	}
}

func TestDequantizeWeightBlockwise(t *testing.T) {
	// Matriks 4x4, block 2x2.
	qvalues := []int8{1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16}
	qt, err := tensor.NewTensor(tensorTypeInt8(), int64(4), int64(4))
	if err != nil {
		t.Fatalf("NewTensor: %v", err)
	}
	if err := tensor.Write(qt, qvalues); err != nil {
		qt.Close()
		t.Fatalf("Write: %v", err)
	}
	defer qt.Close()

	params := BlockWeightQuantParams{
		BlockM:     2,
		BlockN:     2,
		Scales:     []float64{0.5, 0.5, 0.5, 0.5},
		ZeroPoints: []int64{0, 0, 0, 0},
	}
	back, err := DequantizeWeightBlockwise(qt, int64(4), int64(4), params)
	if err != nil {
		t.Fatalf("DequantizeWeightBlockwise: %v", err)
	}
	// Semua nilai dikalikan 0.5.
	expected := []float32{0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 4.5, 5.0, 5.5, 6.0, 6.5, 7.0, 7.5, 8.0}
	for i, v := range expected {
		if back[i] != v {
			t.Fatalf("back[%d] = %g, want %g", i, back[i], v)
		}
	}
}

func TestQuantizeDequantizeWeightBlockwiseRoundTrip(t *testing.T) {
	m, n := int64(8), int64(8)
	matrix := make([]float32, m*n)
	for i := int64(0); i < m*n; i++ {
		matrix[i] = float32(i%10 - 5)
	}
	params := BlockWeightQuantParams{
		BlockM:     4,
		BlockN:     4,
		Scales:     make([]float64, 4),
		ZeroPoints: make([]int64, 4),
	}
	for i := range params.Scales {
		params.Scales[i] = 0.5
	}

	q, err := QuantizeWeightBlockwise(matrix, m, n, params)
	if err != nil {
		t.Fatalf("QuantizeWeightBlockwise: %v", err)
	}
	defer q.Close()

	back, err := DequantizeWeightBlockwise(q, m, n, params)
	if err != nil {
		t.Fatalf("DequantizeWeightBlockwise: %v", err)
	}
	// Toleransi 0.5 karena kuantisasi dengan skala 0.5.
	for i := int64(0); i < m*n; i++ {
		q := int8(math.Round(float64(matrix[i]) / 0.5))
		expected := float32(float64(q) * 0.5)
		if math_abs(float64(back[i])-float64(expected)) > 0.51 {
			t.Fatalf("back[%d] = %g, expected ~%g", i, back[i], expected)
		}
	}
}

func TestQuantizeWeightBlockwiseErrors(t *testing.T) {
	matrix := []float32{1.0, 2.0, 3.0, 4.0}
	params := BlockWeightQuantParams{
		BlockM:     2,
		BlockN:     2,
		Scales:     []float64{1.0},
		ZeroPoints: []int64{0},
	}

	// Nil matrix.
	if _, err := QuantizeWeightBlockwise(nil, 2, 2, params); err == nil {
		t.Fatal("expected error for nil matrix")
	}
	// Wrong length.
	if _, err := QuantizeWeightBlockwise(matrix, 2, 3, params); err == nil {
		t.Fatal("expected error for wrong matrix length")
	}
	// Zero blockM.
	p2 := BlockWeightQuantParams{BlockM: 0, BlockN: 2, Scales: []float64{1.0}, ZeroPoints: []int64{0}}
	if _, err := QuantizeWeightBlockwise(matrix, 2, 2, p2); err == nil {
		t.Fatal("expected error for zero blockM")
	}
}

func TestDequantizeWeightBlockwiseErrors(t *testing.T) {
	qt, err := tensor.NewTensor(tensorTypeInt8(), int64(2), int64(2))
	if err != nil {
		t.Fatalf("NewTensor: %v", err)
	}
	defer qt.Close()

	params := BlockWeightQuantParams{
		BlockM:     2,
		BlockN:     2,
		Scales:     []float64{1.0},
		ZeroPoints: []int64{0},
	}

	// Nil tensor.
	if _, err := DequantizeWeightBlockwise(nil, 2, 2, params); err == nil {
		t.Fatal("expected error for nil tensor")
	}
	// Wrong dtype.
	floatT, err := tensor.NewTensor(tensorTypeFloat32(), int64(2), int64(2))
	if err != nil {
		t.Fatalf("NewTensor: %v", err)
	}
	defer floatT.Close()
	if _, err := DequantizeWeightBlockwise(floatT, 2, 2, params); err == nil {
		t.Fatal("expected error for float32 tensor")
	}
}

func TestQuantizedMatMulBlockwise(t *testing.T) {
	// A = [[1, 2], [3, 4]] (2x2), B = [[5, 6], [7, 8]] (2x2)
	// C = A*B = [[19, 22], [43, 50]]
	aValues := []int8{1, 2, 3, 4}
	bValues := []int8{5, 6, 7, 8}

	a, err := tensor.NewTensor(tensorTypeInt8(), int64(2), int64(2))
	if err != nil {
		t.Fatalf("NewTensor: %v", err)
	}
	if err := tensor.Write(a, aValues); err != nil {
		a.Close()
		t.Fatalf("Write: %v", err)
	}
	defer a.Close()

	b, err := tensor.NewTensor(tensorTypeInt8(), int64(2), int64(2))
	if err != nil {
		t.Fatalf("NewTensor: %v", err)
	}
	if err := tensor.Write(b, bValues); err != nil {
		b.Close()
		t.Fatalf("Write: %v", err)
	}
	defer b.Close()

	paramsA := BlockWeightQuantParams{
		BlockM:     2,
		BlockN:     2,
		Scales:     []float64{0.1},
		ZeroPoints: []int64{0},
	}
	paramsB := BlockWeightQuantParams{
		BlockM:     2,
		BlockN:     2,
		Scales:     []float64{0.1},
		ZeroPoints: []int64{0},
	}
	out, err := QuantizedMatMulBlockwise(a, b, paramsA, paramsB)
	if err != nil {
		t.Fatalf("QuantizedMatMulBlockwise: %v", err)
	}
	defer out.Close()

	values, err := tensor.Read[float32](out)
	if err != nil {
		t.Fatalf("Read: %v", err)
	}
	// Expected: [19, 22, 43, 50] * 0.1 * 0.1 = [0.19, 0.22, 0.43, 0.50]
	expected := []float32{0.19, 0.22, 0.43, 0.50}
	for i, v := range expected {
		if math_abs(float64(values[i])-float64(v)) > 1e-6 {
			t.Fatalf("values[%d] = %g, want %g", i, values[i], v)
		}
	}
}

func TestQuantizedMatMulBlockwiseErrors(t *testing.T) {
	a, _ := tensor.NewTensor(tensorTypeInt8(), int64(2), int64(2))
	defer a.Close()

	// Nil tensor.
	if _, err := QuantizedMatMulBlockwise(nil, a, BlockWeightQuantParams{}, BlockWeightQuantParams{}); err == nil {
		t.Fatal("expected error for nil tensor a")
	}
	if _, err := QuantizedMatMulBlockwise(a, nil, BlockWeightQuantParams{}, BlockWeightQuantParams{}); err == nil {
		t.Fatal("expected error for nil tensor b")
	}
	// Wrong dtype.
	floatA, _ := tensor.NewTensor(tensorTypeFloat32(), int64(2), int64(2))
	defer floatA.Close()
	if _, err := QuantizedMatMulBlockwise(floatA, a, BlockWeightQuantParams{}, BlockWeightQuantParams{}); err == nil {
		t.Fatal("expected error for float32 tensor")
	}
}
