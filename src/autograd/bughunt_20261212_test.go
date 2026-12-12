package autograd

import (
	"context"
	"reflect"
	"testing"

	"github.com/adhitiad/gotorch/src/tensor"
)

// Regresi bug-hunt 2026-12-12 (B9): Tape.Reshape menangkap slice
// newShape pemanggil di closure Forward/Recompute/GraphForward tanpa
// menyalin; mutasi slice setelah pencatatan mengubah evaluasi JVP.
// Transpose dan Split pada paket yang sama sudah menyalin defensif.
func TestReshapeCopiesCallerShapeSlice(t *testing.T) {
	input, err := tensor.From([]float64{1, 2, 3, 4, 5, 6}, 6)
	if err != nil {
		t.Fatal(err)
	}
	defer input.Close()
	seed, err := tensor.From([]float64{1, 1, 1, 1, 1, 1}, 6)
	if err != nil {
		t.Fatal(err)
	}
	defer seed.Close()

	tape := NewTape()
	defer tape.Close()
	x, err := tape.NewVariable(input, true)
	if err != nil {
		t.Fatal(err)
	}
	dims := []int64{2, 3}
	y, err := tape.Reshape(x, dims...)
	if err != nil {
		t.Fatal(err)
	}
	// Pemanggil memutasi slice-nya setelah pencatatan op.
	dims[0], dims[1] = 3, 2

	tangent, err := tape.JVP(context.Background(), y, map[*Variable]*tensor.Tensor{x: seed})
	if err != nil {
		t.Fatalf("JVP after caller mutated dims: %v", err)
	}
	defer tangent.Close()
	meta, err := tangent.Metadata()
	if err != nil {
		t.Fatal(err)
	}
	if got := meta.Shape().Dims(); !reflect.DeepEqual(got, []int64{2, 3}) {
		t.Fatalf("JVP tangent shape = %v, want original [2 3]", got)
	}
	values, err := tensor.Read[float64](tangent)
	if err != nil {
		t.Fatal(err)
	}
	if !reflect.DeepEqual(values, []float64{1, 1, 1, 1, 1, 1}) {
		t.Fatalf("JVP tangent values = %v, want all ones", values)
	}
}
