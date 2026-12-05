package compute

import (
	"context"
	"math"
	"testing"

	"github.com/adhitiad/gotorch/src/dtype"
	"github.com/adhitiad/gotorch/src/tensor"
)

func TestReferenceBatchedMatMulParity(t *testing.T) {
	a := fusedTestArg(t, dtype.Float32, []int64{2, 2, 2}, []float64{1, 0, 0, 1, 1, 2, 3, 4})
	b := fusedTestArg(t, dtype.Float32, []int64{2, 2}, []float64{1, 1, 1, 1})
	out := fusedTestOut(t, dtype.Float32, []int64{2, 2, 2})
	runFusedReference(t, OpMatMul, dtype.Float32, []Argument{a, b}, out)
	assertFusedValues(t, out, dtype.Float32, []float64{1, 1, 1, 1, 3, 3, 7, 7})
}

func TestReferenceBatchedFusedMatMulReluParity(t *testing.T) {
	a := fusedTestArg(t, dtype.Float32, []int64{2, 2, 2}, []float64{1, -2, 3, -4, -1, 2, -3, 4})
	b := fusedTestArg(t, dtype.Float32, []int64{2, 2}, []float64{1, 0, 0, 1})
	out := fusedTestOut(t, dtype.Float32, []int64{2, 2, 2})
	runFusedReference(t, OpFusedMatMulRelu, dtype.Float32, []Argument{a, b}, out)
	assertFusedValues(t, out, dtype.Float32, []float64{1, 0, 3, 0, 0, 2, 0, 4})
}

func TestReferenceTransposeReshapeParity(t *testing.T) {
	in := fusedTestArg(t, dtype.Float32, []int64{2, 3}, []float64{1, 2, 3, 4, 5, 6})
	transposed := fusedTestOut(t, dtype.Float32, []int64{3, 2})
	spec := KernelSpec{Operation: OpTranspose, DType: dtype.Float32, Layout: tensor.LayoutContiguous, Axes: []int{1, 0}}
	if err := Run(context.Background(), NewReferenceCPUBackend(), spec, Invocation{Inputs: []Argument{in}, Outputs: []Argument{transposed}}); err != nil {
		t.Fatalf("Run transpose: %v", err)
	}
	assertFusedValues(t, transposed, dtype.Float32, []float64{1, 4, 2, 5, 3, 6})

	reshaped := fusedTestOut(t, dtype.Float32, []int64{3, 2})
	reshapeSpec := KernelSpec{Operation: OpReshape, DType: dtype.Float32, Layout: tensor.LayoutContiguous}
	if err := Run(context.Background(), NewReferenceCPUBackend(), reshapeSpec, Invocation{Inputs: []Argument{in}, Outputs: []Argument{reshaped}}); err != nil {
		t.Fatalf("Run reshape: %v", err)
	}
	assertFusedValues(t, reshaped, dtype.Float32, []float64{1, 2, 3, 4, 5, 6})
}

func TestReferenceConv2DParity(t *testing.T) {
	x := fusedTestArg(t, dtype.Float32, []int64{1, 1, 3, 3}, []float64{1, 2, 3, 4, 5, 6, 7, 8, 9})
	w := fusedTestArg(t, dtype.Float32, []int64{1, 1, 2, 2}, []float64{1, 1, 1, 1})
	out := fusedTestOut(t, dtype.Float32, []int64{1, 1, 2, 2})
	spec := KernelSpec{Operation: OpConv2D, DType: dtype.Float32, Layout: tensor.LayoutContiguous}
	if err := Run(context.Background(), NewReferenceCPUBackend(), spec, Invocation{Inputs: []Argument{x, w}, Outputs: []Argument{out}}); err != nil {
		t.Fatalf("Run conv2d: %v", err)
	}
	assertFusedValues(t, out, dtype.Float32, []float64{12, 16, 24, 28})

	paddedOut := fusedTestOut(t, dtype.Float32, []int64{1, 1, 4, 4})
	paddedSpec := KernelSpec{
		Operation: OpConv2D, DType: dtype.Float32, Layout: tensor.LayoutContiguous,
		Stride: []int{1, 1}, Padding: []int{1, 1},
	}
	if err := Run(context.Background(), NewReferenceCPUBackend(), paddedSpec, Invocation{Inputs: []Argument{x, w}, Outputs: []Argument{paddedOut}}); err != nil {
		t.Fatalf("Run padded conv2d: %v", err)
	}
	assertFusedValues(t, paddedOut, dtype.Float32, []float64{
		1, 3, 5, 3,
		5, 12, 16, 9,
		11, 24, 28, 15,
		7, 15, 17, 9,
	})
}

func TestReferenceSoftmaxParity(t *testing.T) {
	in := fusedTestArg(t, dtype.Float32, []int64{2, 3}, []float64{1, 2, 3, 0, 0, 0})
	out := fusedTestOut(t, dtype.Float32, []int64{2, 3})
	runFusedReference(t, OpSoftmax, dtype.Float32, []Argument{in}, out)
	max := 3.0
	sum := math.Exp(1-max) + math.Exp(2-max) + math.Exp(3-max)
	want := []float64{math.Exp(-2) / sum, math.Exp(-1) / sum, 1 / sum, 1.0 / 3, 1.0 / 3, 1.0 / 3}
	assertFusedValues(t, out, dtype.Float32, want)
}

func TestReferenceShapeOpsSupportsRejections(t *testing.T) {
	backend := NewReferenceCPUBackend()
	in := fusedTestArg(t, dtype.Float32, []int64{2, 3}, []float64{1, 2, 3, 4, 5, 6})
	out23 := fusedTestOut(t, dtype.Float32, []int64{2, 3})
	badPerm := KernelSpec{Operation: OpTranspose, DType: dtype.Float32, Layout: tensor.LayoutContiguous, Axes: []int{0, 0}}
	if backend.Supports(badPerm, Invocation{Inputs: []Argument{in}, Outputs: []Argument{out23}}) {
		t.Fatal("duplicate transpose perm should not be supported")
	}
	x := fusedTestArg(t, dtype.Float32, []int64{1, 1, 3, 3}, []float64{1, 2, 3, 4, 5, 6, 7, 8, 9})
	wBad := fusedTestArg(t, dtype.Float32, []int64{1, 2, 2, 2}, []float64{1, 1, 1, 1, 1, 1, 1, 1})
	convOut := fusedTestOut(t, dtype.Float32, []int64{1, 1, 2, 2})
	convSpec := KernelSpec{Operation: OpConv2D, DType: dtype.Float32, Layout: tensor.LayoutContiguous}
	if backend.Supports(convSpec, Invocation{Inputs: []Argument{x, wBad}, Outputs: []Argument{convOut}}) {
		t.Fatal("conv channel mismatch should not be supported")
	}
}
