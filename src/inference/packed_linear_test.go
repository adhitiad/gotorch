package inference

import (
	"math"
	"testing"

	"github.com/adhitiad/gotorch/src/autograd"
	"github.com/adhitiad/gotorch/src/compute"
	"github.com/adhitiad/gotorch/src/dtype"
	"github.com/adhitiad/gotorch/src/interop"
	"github.com/adhitiad/gotorch/src/nn"
	"github.com/adhitiad/gotorch/src/tensor"
)

// TestPackedLinearMatchesDequantizedReference membuktikan jalur packed
// (compute.PackedMatVec via nn.PackedLinear) menghasilkan nilai yang sama
// dengan dekuantisasi penuh referensi interop untuk tipe Q4_0.
func TestPackedLinearMatchesDequantizedReference(t *testing.T) {
	payload := append(q4BlockBytes(0x4000, 0x21), q4BlockBytes(0x3c00, 0x11)...)
	reference, err := interop.DequantizeGGMLTensor(interop.GGMLTypeQ4_0, payload, 64)
	if err != nil {
		t.Fatal(err)
	}

	layer, err := nn.NewPackedLinear("packed", nn.PackedLinearConfig{
		In: 32, Out: 2, Type: compute.PackedGGMLQ4_0, Packed: payload, DType: dtype.Float64,
	})
	if err != nil {
		t.Fatalf("NewPackedLinear: %v", err)
	}
	defer layer.Close()

	inputValues := make([]float64, 32)
	for i := range inputValues {
		inputValues[i] = float64(i%5 - 2)
	}
	inputTensor, err := tensor.From(inputValues, 1, 32)
	if err != nil {
		t.Fatal(err)
	}
	tape := autograd.NewTape()
	defer tape.Close()
	nnCtx, err := nn.NewContext(tape)
	if err != nil {
		t.Fatal(err)
	}
	if err := nn.RegisterOperations(tape); err != nil {
		t.Fatal(err)
	}
	inputVar, err := tape.NewVariable(inputTensor, false)
	_ = inputTensor.Close()
	if err != nil {
		t.Fatal(err)
	}
	outVar, err := layer.Forward(nnCtx, inputVar)
	if err != nil {
		t.Fatalf("PackedLinear Forward: %v", err)
	}
	outTensor, err := outVar.Value()
	if err != nil {
		t.Fatal(err)
	}
	defer outTensor.Close()
	got, err := tensor.Read[float64](outTensor)
	if err != nil {
		t.Fatal(err)
	}
	if len(got) != 2 {
		t.Fatalf("output len=%d want 2", len(got))
	}
	for row := 0; row < 2; row++ {
		var want float64
		for i := 0; i < 32; i++ {
			want += inputValues[i] * float64(reference[row*32+i])
		}
		if diff := math.Abs(got[row] - want); diff > 1e-9 {
			t.Fatalf("row %d got=%v want=%v diff=%v", row, got[row], want, diff)
		}
	}

	// Panjang packed yang salah ditolak di konstruksi.
	if _, err := nn.NewPackedLinear("bad", nn.PackedLinearConfig{
		In: 32, Out: 2, Type: compute.PackedGGMLQ4_0, Packed: payload[:10],
	}); err == nil {
		t.Fatal("packed sepanjang salah harus ditolak")
	}
}
