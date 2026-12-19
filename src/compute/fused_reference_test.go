package compute

import (
	"context"
	"math"
	"testing"

	"github.com/adhitiad/gotorch/src/dtype"
	"github.com/adhitiad/gotorch/src/shape"
	"github.com/adhitiad/gotorch/src/storage"
	"github.com/adhitiad/gotorch/src/tensor"
)

func fusedTestArg(tb testing.TB, dt dtype.DType, dims []int64, values []float64) Argument {
	tb.Helper()
	sh, err := shape.New(dims...)
	if err != nil {
		tb.Fatal(err)
	}
	meta, err := tensor.NewMetadata(dt, sh)
	if err != nil {
		tb.Fatal(err)
	}
	size, err := meta.RequiredBytes()
	if err != nil {
		tb.Fatal(err)
	}
	backing, err := storage.NewHeapAllocator().Allocate(context.Background(), size)
	if err != nil {
		tb.Fatal(err)
	}
	tb.Cleanup(func() { _ = backing.Release() })
	arg := Argument{Metadata: meta, Storage: backing}
	for i, value := range values {
		if err := writeFloat(arg, int64(i), dt, value); err != nil {
			tb.Fatal(err)
		}
	}
	return arg
}

func fusedTestOut(tb testing.TB, dt dtype.DType, dims []int64) Argument {
	tb.Helper()
	count := int64(1)
	for _, d := range dims {
		count *= d
	}
	return fusedTestArg(tb, dt, dims, make([]float64, count))
}

func runFusedReference(t *testing.T, op string, dt dtype.DType, inputs []Argument, out Argument) {
	t.Helper()
	spec := KernelSpec{Operation: op, DType: dt, Layout: tensor.LayoutContiguous}
	call := Invocation{Inputs: inputs, Outputs: []Argument{out}}
	if err := Run(context.Background(), NewReferenceCPUBackend(), spec, call); err != nil {
		t.Fatalf("Run %s: %v", op, err)
	}
}

func assertFusedValues(t *testing.T, out Argument, dt dtype.DType, want []float64) {
	t.Helper()
	for i, w := range want {
		got, err := readFloat(out, int64(i), dt)
		if err != nil {
			t.Fatalf("readFloat %d: %v", i, err)
		}
		if math.Abs(got-w) > 1e-5*(1+math.Abs(w)) {
			t.Fatalf("index %d = %g, want %g", i, got, w)
		}
	}
}

func TestReferenceFusedElementwiseParity(t *testing.T) {
	cases := []struct {
		name string
		op   string
		dt   dtype.DType
		ins  [][3]interface{}
		want []float64
	}{
		{
			name: "add_relu",
			op:   OpFusedAddRelu,
			dt:   dtype.Float32,
			ins: [][3]interface{}{
				{[]int64{4}, []float64{-1, 2, -3, 4}},
				{[]int64{4}, []float64{1, 1, 1, 1}},
			},
			want: []float64{0, 3, 0, 5},
		},
		{
			name: "add_relu_broadcast",
			op:   OpFusedAddRelu,
			dt:   dtype.Float32,
			ins: [][3]interface{}{
				{[]int64{2, 1}, []float64{-1, 2}},
				{[]int64{3}, []float64{10, 20, 30}},
			},
			want: []float64{9, 19, 29, 12, 22, 32},
		},
		{
			name: "add_add_f64",
			op:   OpFusedAddAdd,
			dt:   dtype.Float64,
			ins: [][3]interface{}{
				{[]int64{2}, []float64{1, 2}},
				{[]int64{2}, []float64{3, 4}},
				{[]int64{2}, []float64{10, 20}},
			},
			want: []float64{14, 26},
		},
		{
			name: "add_sigmoid",
			op:   OpFusedAddSigmoid,
			dt:   dtype.Float32,
			ins: [][3]interface{}{
				{[]int64{4}, []float64{-1, 2, -3, 4}},
				{[]int64{4}, []float64{1, 1, 1, 1}},
			},
			want: []float64{0.5, 0.9525741268224334, 0.11920292202211755, 0.9933071490757153},
		},
		{
			name: "add_sigmoid_broadcast_f64",
			op:   OpFusedAddSigmoid,
			dt:   dtype.Float64,
			ins: [][3]interface{}{
				{[]int64{2, 1}, []float64{0, 1}},
				{[]int64{3}, []float64{-1, 0, 1}},
			},
			want: []float64{0.2689414213699951, 0.5, 0.7310585786300049, 0.5, 0.7310585786300049, 0.8807970779778823},
		},
		{
			name: "mul_add",
			op:   OpFusedMulAdd,
			dt:   dtype.Float32,
			ins: [][3]interface{}{
				{[]int64{3}, []float64{1, 2, 3}},
				{[]int64{3}, []float64{4, 5, 6}},
				{[]int64{3}, []float64{10, 20, 30}},
			},
			want: []float64{14, 30, 48},
		},
		{
			name: "mul_mul",
			op:   OpFusedMulMul,
			dt:   dtype.Float32,
			ins: [][3]interface{}{
				{[]int64{2}, []float64{2, 3}},
				{[]int64{2}, []float64{4, 5}},
				{[]int64{2}, []float64{10, 100}},
			},
			want: []float64{80, 1500},
		},
		{
			name: "elementwise_chain",
			op:   OpFusedElementwiseChain,
			dt:   dtype.Float32,
			ins: [][3]interface{}{
				{[]int64{2}, []float64{1, 2}},
				{[]int64{2}, []float64{3, 4}},
				{[]int64{2}, []float64{10, 100}},
			},
			want: []float64{40, 600},
		},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			inputs := make([]Argument, 0, len(tc.ins))
			var outDims []int64
			for _, in := range tc.ins {
				dims := in[0].([]int64)
				values := in[1].([]float64)
				inputs = append(inputs, fusedTestArg(t, tc.dt, dims, values))
				// Output dims are the broadcast of all inputs; cases above
				// use either equal shapes or the [2,1]x[3] broadcast.
				if len(dims) == 2 && dims[0] == 2 && dims[1] == 1 {
					outDims = []int64{2, 3}
				} else if outDims == nil {
					outDims = dims
				}
			}
			out := fusedTestOut(t, tc.dt, outDims)
			runFusedReference(t, tc.op, tc.dt, inputs, out)
			assertFusedValues(t, out, tc.dt, tc.want)
		})
	}
}

func TestReferenceFusedMatMulReluParity(t *testing.T) {
	a := fusedTestArg(t, dtype.Float32, []int64{2, 2}, []float64{2, -1, 0, -3})
	b := fusedTestArg(t, dtype.Float32, []int64{2, 2}, []float64{1, 0, 0, 1})
	out := fusedTestOut(t, dtype.Float32, []int64{2, 2})
	runFusedReference(t, OpFusedMatMulRelu, dtype.Float32, []Argument{a, b}, out)
	assertFusedValues(t, out, dtype.Float32, []float64{2, 0, 0, 0})
}

func TestReferenceFusedSupportsRejectsIncompatibleBroadcast(t *testing.T) {
	a := fusedTestArg(t, dtype.Float32, []int64{2}, []float64{1, 2})
	b := fusedTestArg(t, dtype.Float32, []int64{3}, []float64{1, 2, 3})
	out := fusedTestOut(t, dtype.Float32, []int64{2})
	spec := KernelSpec{Operation: OpFusedAddRelu, DType: dtype.Float32, Layout: tensor.LayoutContiguous}
	call := Invocation{Inputs: []Argument{a, b}, Outputs: []Argument{out}}
	backend := NewReferenceCPUBackend()
	if backend.Supports(spec, call) {
		t.Fatal("incompatible broadcast should not be supported")
	}
	if err := Run(context.Background(), backend, spec, call); err == nil {
		t.Fatal("Run with incompatible broadcast should fail")
	}
}
