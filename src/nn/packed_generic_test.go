package nn

import (
	"testing"

	"github.com/adhitiad/gotorch/src/dtype"
	"github.com/adhitiad/gotorch/src/tensor"
)

// fakePackedWeight adalah bobot packed tanpa materialisasi dense untuk tes
// binding generik: menyimpan w [out,in] dan menghitung y = W x.
type fakePackedWeight struct {
	in, out int64
	w       []float32
}

func (f fakePackedWeight) InFeatures() int64  { return f.in }
func (f fakePackedWeight) OutFeatures() int64 { return f.out }
func (f fakePackedWeight) MatVec(x, out []float32) error {
	for o := int64(0); o < f.out; o++ {
		var acc float64
		for i := int64(0); i < f.in; i++ {
			acc += float64(f.w[o*f.in+i]) * float64(x[i])
		}
		out[o] = float32(acc)
	}
	return nil
}

// TestPackedLinearFromWeightForward memastikan binding packed generik
// menghasilkan y = W x (+ bias nol) yang sama dengan perhitungan dense.
func TestPackedLinearFromWeightForward(t *testing.T) {
	tape, err := NewTape()
	if err != nil {
		t.Fatal(err)
	}
	defer tape.Close()
	ctx, err := NewContext(tape)
	if err != nil {
		t.Fatal(err)
	}
	// W [2,3]: baris0 = [1,0,-1], baris1 = [0.5,0.5,0.5].
	weight := fakePackedWeight{in: 3, out: 2, w: []float32{1, 0, -1, 0.5, 0.5, 0.5}}
	layer, err := NewPackedLinearFromWeight("fc", weight, true, dtype.Float32)
	if err != nil {
		t.Fatalf("NewPackedLinearFromWeight: %v", err)
	}
	defer layer.Close()
	if layer.InputDim() != 3 || layer.OutputDim() != 2 {
		t.Fatalf("dims = %d/%d, want 3/2", layer.InputDim(), layer.OutputDim())
	}
	inputTensor, err := tensor.From([]float32{1, 2, 3}, 1, 3)
	if err != nil {
		t.Fatal(err)
	}
	input, err := tape.NewVariable(inputTensor, false)
	if err != nil {
		t.Fatal(err)
	}
	out, err := layer.Forward(ctx, input)
	if err != nil {
		t.Fatalf("Forward: %v", err)
	}
	value, err := out.Value()
	if err != nil {
		t.Fatal(err)
	}
	defer value.Close()
	got, err := tensor.Read[float32](value)
	if err != nil {
		t.Fatal(err)
	}
	want := []float32{1*1 + 2*0 + 3*(-1), 0.5 * (1 + 2 + 3)}
	if len(got) != len(want) {
		t.Fatalf("output len = %d, want %d", len(got), len(want))
	}
	for i := range want {
		if got[i] != want[i] {
			t.Fatalf("out[%d] = %v, want %v", i, got[i], want[i])
		}
	}
	// Reject invalid weights.
	if _, err := NewPackedLinearFromWeight("bad", nil, false, dtype.Float32); err == nil {
		t.Fatal("nil weight should be rejected")
	}
}
