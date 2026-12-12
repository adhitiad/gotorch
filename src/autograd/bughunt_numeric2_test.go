package autograd

import (
	"context"
	"math"
	"testing"

	"github.com/adhitiad/gotorch/src/tensor"
)

// Regresi A9: graphReduceAxisRule dengan axes kosong harus berarti
// semua sumbu (konsisten normalizeAxes orde-1); sebelumnya count
// tetap 1 (skala mean 6x terlalu besar) dan keepDims=false gagal
// reshape.
func TestGraphReduceAxisRuleEmptyAxesMeansAllAxes(t *testing.T) {
	tape := NewTape()
	defer tape.Close()
	inputTensor, err := tensor.From([]float64{1, 2, 3, 4, 5, 6}, 2, 3)
	if err != nil {
		t.Fatal(err)
	}
	defer inputTensor.Close()
	input, err := tape.NewVariable(inputTensor, true)
	if err != nil {
		t.Fatal(err)
	}
	gradTensor, err := tensor.From([]float64{12}, 1)
	if err != nil {
		t.Fatal(err)
	}
	defer gradTensor.Close()
	grad, err := tape.NewVariable(gradTensor, false)
	if err != nil {
		t.Fatal(err)
	}
	// keepDims=false, mean: setiap elemen = 12/6 = 2.
	out, err := graphReduceAxisRule(tape, grad, input, nil, false, true)
	if err != nil {
		t.Fatalf("graphReduceAxisRule(empty axes): %v", err)
	}
	value, err := out.Value()
	if err != nil {
		t.Fatal(err)
	}
	defer value.Close()
	got, err := tensor.Read[float64](value)
	if err != nil {
		t.Fatal(err)
	}
	if len(got) != 6 {
		t.Fatalf("broadcast gradient len = %d, want 6", len(got))
	}
	for i, v := range got {
		if v != 2 {
			t.Fatalf("gradient[%d] = %v, want 2 (12/6 over all axes)", i, v)
		}
	}
}

// Regresi A4: div backward/forward menghitung y*y sebagai tensor
// float32, yang overflow ke +Inf untuk y=1e20 (gradien benar -1e-20).
func TestDivBackwardLargeFloat32Operands(t *testing.T) {
	tape := NewTape()
	defer tape.Close()
	xTensor, err := tensor.From([]float32{1e20}, 1)
	if err != nil {
		t.Fatal(err)
	}
	defer xTensor.Close()
	yTensor, err := tensor.From([]float32{1e20}, 1)
	if err != nil {
		t.Fatal(err)
	}
	defer yTensor.Close()
	x, err := tape.NewVariable(xTensor, true)
	if err != nil {
		t.Fatal(err)
	}
	y, err := tape.NewVariable(yTensor, true)
	if err != nil {
		t.Fatal(err)
	}
	out, err := tape.Div(x, y)
	if err != nil {
		t.Fatal(err)
	}
	if err := tape.Backward(context.Background(), out); err != nil {
		t.Fatal(err)
	}
	gradY, err := y.Grad()
	if err != nil {
		t.Fatal(err)
	}
	defer gradY.Close()
	gotY, err := tensor.Read[float32](gradY)
	if err != nil {
		t.Fatal(err)
	}
	if gotY[0] != float32(-1e-20) {
		t.Fatalf("grad_y = %v, want -1e-20 (y*y intermediate overflowed to Inf in float32)", gotY[0])
	}
	if math.IsInf(float64(gotY[0]), 0) || gotY[0] == 0 {
		t.Fatalf("grad_y = %v is Inf/zero, want finite -1e-20", gotY[0])
	}
}
