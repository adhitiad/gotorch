package autograd

import (
	"errors"
	"testing"

	"github.com/adhitiad/gotorch/src/dtype"
	"github.com/adhitiad/gotorch/src/errs"
	"github.com/adhitiad/gotorch/src/tensor"
)

// TestVariableMetadataMatchesValue pin kontrak Variable.Metadata: descriptor
// shape/dtype/layout sama dengan nilai asli tanpa menyalin nilai tensor.
func TestVariableMetadataMatchesValue(t *testing.T) {
	input, err := tensor.From([]float32{1, 2, 3, 4, 5, 6}, 2, 3)
	if err != nil {
		t.Fatal(err)
	}
	defer input.Close()
	want, err := input.Metadata()
	if err != nil {
		t.Fatal(err)
	}
	tape := NewTape()
	defer tape.Close()
	variable, err := tape.NewVariable(input, true)
	if err != nil {
		t.Fatal(err)
	}
	metadata, err := variable.Metadata()
	if err != nil {
		t.Fatal(err)
	}
	if metadata.DType() != dtype.Float32 || !metadata.Shape().Equal(want.Shape()) {
		t.Fatalf("Metadata() = %s/%v, want float32/%v", metadata.DType(), metadata.Shape().Dims(), want.Shape().Dims())
	}
	if metadata.Layout() != want.Layout() {
		t.Fatalf("Metadata() layout = %s, want %s", metadata.Layout(), want.Layout())
	}
	// Salinan dims dari descriptor tetap independen dari shape internal.
	dims := metadata.Shape().Dims()
	dims[0] = 99
	if got := metadata.Shape().Dims(); got[0] != 2 {
		t.Fatalf("Metadata dims mutated through Dims(): %v", got)
	}
}

func TestVariableMetadataRejectsInvalidReceivers(t *testing.T) {
	var nilVariable *Variable
	if _, err := nilVariable.Metadata(); !errors.Is(err, errs.ErrInvalidArgument) {
		t.Fatalf("nil variable Metadata() error = %v, want ErrInvalidArgument", err)
	}
	zero := &Variable{}
	if _, err := zero.Metadata(); !errors.Is(err, errs.ErrInvalidArgument) {
		t.Fatalf("zero variable Metadata() error = %v, want ErrInvalidArgument", err)
	}
	value, err := tensor.From([]float64{1}, 1)
	if err != nil {
		t.Fatal(err)
	}
	defer value.Close()
	tape := NewTape()
	variable, err := tape.NewVariable(value, false)
	if err != nil {
		t.Fatal(err)
	}
	if err := tape.Close(); err != nil {
		t.Fatal(err)
	}
	if _, err := variable.Metadata(); !errors.Is(err, errs.ErrInvalidArgument) {
		t.Fatalf("closed tape Metadata() error = %v, want ErrInvalidArgument", err)
	}
}
