package compute

import (
	"context"
	"errors"
	"testing"

	"github.com/adhitiad/gotorch/src/dtype"
	"github.com/adhitiad/gotorch/src/errs"
	"github.com/adhitiad/gotorch/src/tensor"
)

func TestReferenceReduceAxes(t *testing.T) {
	backend := NewReferenceCPUBackend()
	ctx := context.Background()
	in := floatArg(t, []float64{1, 2, 3, 4, 5, 6}, 2, 3)

	out0 := outputArg(t, 3)
	if err := Run(ctx, backend, KernelSpec{Operation: OpSumAxes, DType: dtype.Float64, Layout: tensor.LayoutContiguous, Axes: []int{0}}, Invocation{Inputs: []Argument{in}, Outputs: []Argument{out0}}); err != nil {
		t.Fatal(err)
	}
	got0 := readFixture(t, out0, 3)
	want0 := []float64{5, 7, 9}
	for i := range want0 {
		if got0[i] != want0[i] {
			t.Fatalf("sum axis0 i=%d got=%v want=%v", i, got0[i], want0[i])
		}
	}

	out1k := outputArg(t, 2, 1)
	if err := Run(ctx, backend, KernelSpec{Operation: OpMeanAxes, DType: dtype.Float64, Layout: tensor.LayoutContiguous, Axes: []int{-1}, KeepDims: true}, Invocation{Inputs: []Argument{in}, Outputs: []Argument{out1k}}); err != nil {
		t.Fatal(err)
	}
	got1k := readFixture(t, out1k, 2)
	want1k := []float64{2, 5}
	for i := range want1k {
		if got1k[i] != want1k[i] {
			t.Fatalf("mean axis-1 keepdims i=%d got=%v want=%v", i, got1k[i], want1k[i])
		}
	}

	empty := floatArg(t, []float64{}, 0, 3)
	outEmpty := outputArg(t, 3)
	err := Run(ctx, backend, KernelSpec{Operation: OpMeanAxes, DType: dtype.Float64, Layout: tensor.LayoutContiguous, Axes: []int{0}}, Invocation{Inputs: []Argument{empty}, Outputs: []Argument{outEmpty}})
	if !errors.Is(err, errs.ErrInvalidArgument) {
		t.Fatalf("mean empty err=%v", err)
	}
}
