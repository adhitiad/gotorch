package quantization

import (
	"testing"

	"github.com/adhitiad/gotorch/src/dtype"
	"github.com/adhitiad/gotorch/src/tensor"
)

func perTensorParams(scale float64) QuantParams {
	return QuantParams{
		Scheme:     SchemePerTensor,
		Scales:     []float64{scale},
		ZeroPoints: []int64{0},
	}
}

func TestQuantizedMatMul(t *testing.T) {
	// A = [[1, 2], [3, 4]] (2x2), B = [[5, 6], [7, 8]] (2x2)
	// C = A*B = [[19, 22], [43, 50]]
	a, err := tensor.NewTensor(dtype.Int8, int64(2), int64(2))
	if err != nil {
		t.Fatalf("NewTensor: %v", err)
	}
	if err := tensor.Write(a, []int8{1, 2, 3, 4}); err != nil {
		a.Close()
		t.Fatalf("Write: %v", err)
	}
	defer a.Close()

	b, err := tensor.NewTensor(dtype.Int8, int64(2), int64(2))
	if err != nil {
		t.Fatalf("NewTensor: %v", err)
	}
	if err := tensor.Write(b, []int8{5, 6, 7, 8}); err != nil {
		b.Close()
		t.Fatalf("Write: %v", err)
	}
	defer b.Close()

	params := perTensorParams(0.1)
	out, err := QuantizedMatMul(a, b, params, params)
	if err != nil {
		t.Fatalf("QuantizedMatMul: %v", err)
	}
	defer out.Close()

	values, err := tensor.Read[float32](out)
	if err != nil {
		t.Fatalf("Read: %v", err)
	}
	// Expected: C[i][j] = sum(A[i][k]*B[k][j]) * 0.1 * 0.1 = sum * 0.01
	// [19, 22, 43, 50] * 0.01 = [0.19, 0.22, 0.43, 0.50]
	expected := []float32{0.19, 0.22, 0.43, 0.50}
	for i, v := range expected {
		if math_abs(float64(values[i])-float64(v)) > 1e-6 {
			t.Fatalf("values[%d] = %g, want %g", i, values[i], v)
		}
	}
}

func TestQuantizedMatMulErrors(t *testing.T) {
	a, _ := tensor.NewTensor(dtype.Int8, int64(2), int64(2))
	defer a.Close()

	// Nil tensor.
	if _, err := QuantizedMatMul(nil, a, perTensorParams(0.1), perTensorParams(0.1)); err == nil {
		t.Fatal("expected error for nil tensor a")
	}
	if _, err := QuantizedMatMul(a, nil, perTensorParams(0.1), perTensorParams(0.1)); err == nil {
		t.Fatal("expected error for nil tensor b")
	}
	// Wrong dtype (float32 instead of int8).
	floatA, _ := tensor.From[float32]([]float32{1, 2}, 2)
	defer floatA.Close()
	if _, err := QuantizedMatMul(floatA, a, perTensorParams(0.1), perTensorParams(0.1)); err == nil {
		t.Fatal("expected error for float32 tensor")
	}
	// Dimension mismatch: 2x2 * 3x3.
	c, _ := tensor.NewTensor(dtype.Int8, int64(3), int64(3))
	defer c.Close()
	if _, err := QuantizedMatMul(a, c, perTensorParams(0.1), perTensorParams(0.1)); err == nil {
		t.Fatal("expected error for dimension mismatch")
	}
}

func TestQuantizedAdd(t *testing.T) {
	a, err := tensor.From[int8]([]int8{10, 20, 30}, 3)
	if err != nil {
		t.Fatalf("tensor.From: %v", err)
	}
	defer a.Close()
	b, err := tensor.From[int8]([]int8{1, 2, 3}, 3)
	if err != nil {
		t.Fatalf("tensor.From: %v", err)
	}
	defer b.Close()

	params := perTensorParams(0.5)
	out, err := QuantizedAdd(a, b, params, params)
	if err != nil {
		t.Fatalf("QuantizedAdd: %v", err)
	}
	defer out.Close()

	values, err := tensor.Read[int8](out)
	if err != nil {
		t.Fatalf("Read: %v", err)
	}
	// a=10*0.5=5, b=1*0.5=0.5, sum=5.5, q=round(5.5/0.5)=11
	// a=20*0.5=10, b=2*0.5=1, sum=11, q=22
	// a=30*0.5=15, b=3*0.5=1.5, sum=16.5, q=33
	expected := []int8{11, 22, 33}
	for i, v := range expected {
		if values[i] != v {
			t.Fatalf("values[%d] = %d, want %d", i, values[i], v)
		}
	}
}

func TestQuantizedMul(t *testing.T) {
	a, err := tensor.From[int8]([]int8{4, 6}, 2)
	if err != nil {
		t.Fatalf("tensor.From: %v", err)
	}
	defer a.Close()
	b, err := tensor.From[int8]([]int8{3, 5}, 2)
	if err != nil {
		t.Fatalf("tensor.From: %v", err)
	}
	defer b.Close()

	paramsA := perTensorParams(0.5)
	paramsB := perTensorParams(0.2)
	out, err := QuantizedMul(a, b, paramsA, paramsB)
	if err != nil {
		t.Fatalf("QuantizedMul: %v", err)
	}
	defer out.Close()

	values, err := tensor.Read[int8](out)
	if err != nil {
		t.Fatalf("Read: %v", err)
	}
	// a=4*0.5=2, b=3*0.2=0.6, prod=1.2, scaleOut=0.1, q=round(1.2/0.1)=12
	// a=6*0.5=3, b=5*0.2=1.0, prod=3.0, q=30
	expected := []int8{12, 30}
	for i, v := range expected {
		if values[i] != v {
			t.Fatalf("values[%d] = %d, want %d", i, values[i], v)
		}
	}
}

func TestQuantizedKernelsShapeMismatch(t *testing.T) {
	a, _ := tensor.From[int8]([]int8{1, 2, 3}, 3)
	defer a.Close()
	b, _ := tensor.From[int8]([]int8{1, 2}, 2)
	defer b.Close()

	params := perTensorParams(0.1)
	if _, err := QuantizedAdd(a, b, params, params); err == nil {
		t.Fatal("expected error for shape mismatch")
	}
	if _, err := QuantizedMul(a, b, params, params); err == nil {
		t.Fatal("expected error for shape mismatch")
	}
}
