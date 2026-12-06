package compute_test

import (
	"context"
	"testing"

	"github.com/adhitiad/gotorch/src/autograd"
	"github.com/adhitiad/gotorch/src/compute"
	"github.com/adhitiad/gotorch/src/dtype"
	"github.com/adhitiad/gotorch/src/tensor"
)

// differentialCase membandingkan satu operasi compute reference dengan operasi
// autograd yang ekuivalen pada input yang sama.
type differentialCase struct {
	name     string
	op       string
	inputs   []*tensor.Tensor
	outputs  [][]int64
	axes     []int
	keepDims bool
	build    func(*autograd.Tape, []*autograd.Variable) ([]*autograd.Variable, error)
}

func computeArgument(t *testing.T, x *tensor.Tensor) compute.Argument {
	t.Helper()
	meta, err := x.Metadata()
	if err != nil {
		t.Fatal(err)
	}
	storage, offset, err := x.Storage()
	if err != nil {
		t.Fatal(err)
	}
	return compute.Argument{Metadata: meta, Storage: storage, Offset: offset}
}

func tensorOf(t *testing.T, values []float64, dims ...int64) *tensor.Tensor {
	t.Helper()
	x, err := tensor.From(values, dims...)
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { _ = x.Close() })
	return x
}

func intTensorOf(t *testing.T, values []int32, dims ...int64) *tensor.Tensor {
	t.Helper()
	x, err := tensor.From(values, dims...)
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { _ = x.Close() })
	return x
}

func readFloat64(t *testing.T, x *tensor.Tensor) []float64 {
	t.Helper()
	values, err := tensor.Read[float64](x)
	if err != nil {
		t.Fatal(err)
	}
	return values
}

func compareFloatSlices(t *testing.T, name string, got, want []float64, tolerance compute.Tolerance) {
	t.Helper()
	if len(got) != len(want) {
		t.Fatalf("%s: got %d values, want %d", name, len(got), len(want))
	}
	for i := range want {
		if !tolerance.Close(got[i], want[i]) {
			t.Fatalf("%s[%d]: compute=%g autograd=%g", name, i, want[i], got[i])
		}
	}
}

// runDifferential menjalankan compute reference lebih dulu, lalu autograd, dan
// membandingkan setiap output.
func runDifferential(t *testing.T, tc differentialCase) {
	t.Helper()
	backend := compute.NewReferenceCPUBackend()
	inputArgs := make([]compute.Argument, len(tc.inputs))
	for i, input := range tc.inputs {
		inputArgs[i] = computeArgument(t, input)
	}
	computeOutputs := make([]*tensor.Tensor, len(tc.outputs))
	outputArgs := make([]compute.Argument, len(tc.outputs))
	for i, dims := range tc.outputs {
		out, err := tensor.NewTensor(dtype.Float64, dims...)
		if err != nil {
			t.Fatal(err)
		}
		defer out.Close()
		computeOutputs[i] = out
		outputArgs[i] = computeArgument(t, out)
	}
	spec := compute.KernelSpec{
		Operation: tc.op,
		DType:     dtype.Float64,
		Layout:    tensor.LayoutContiguous,
		Axes:      tc.axes,
		KeepDims:  tc.keepDims,
	}
	if err := compute.Run(context.Background(), backend, spec, compute.Invocation{Inputs: inputArgs, Outputs: outputArgs}); err != nil {
		t.Fatalf("%s: compute: %v", tc.name, err)
	}

	tape := autograd.NewTape()
	defer tape.Close()
	variables := make([]*autograd.Variable, len(tc.inputs))
	for i, input := range tc.inputs {
		variable, err := tape.NewVariable(input, false)
		if err != nil {
			t.Fatal(err)
		}
		variables[i] = variable
	}
	autoOutputs, err := tc.build(tape, variables)
	if err != nil {
		t.Fatalf("%s: autograd: %v", tc.name, err)
	}
	if len(autoOutputs) != len(computeOutputs) {
		t.Fatalf("%s: autograd returned %d outputs, compute %d", tc.name, len(autoOutputs), len(computeOutputs))
	}
	tolerance, ok := compute.DefaultTolerance(tc.op, dtype.Float64)
	if !ok {
		tolerance = compute.Tolerance{Abs: 1e-12, Rel: 1e-10}
	}
	for i := range autoOutputs {
		value, err := autoOutputs[i].Value()
		if err != nil {
			t.Fatal(err)
		}
		got := readFloat64(t, value)
		_ = value.Close()
		want := readFloat64(t, computeOutputs[i])
		compareFloatSlices(t, tc.name, got, want, tolerance)
	}
}

func unaryBuild(fn func(*autograd.Tape, *autograd.Variable) (*autograd.Variable, error)) func(*autograd.Tape, []*autograd.Variable) ([]*autograd.Variable, error) {
	return func(tape *autograd.Tape, vs []*autograd.Variable) ([]*autograd.Variable, error) {
		out, err := fn(tape, vs[0])
		if err != nil {
			return nil, err
		}
		return []*autograd.Variable{out}, nil
	}
}

func binaryBuild(fn func(*autograd.Tape, *autograd.Variable, *autograd.Variable) (*autograd.Variable, error)) func(*autograd.Tape, []*autograd.Variable) ([]*autograd.Variable, error) {
	return func(tape *autograd.Tape, vs []*autograd.Variable) ([]*autograd.Variable, error) {
		out, err := fn(tape, vs[0], vs[1])
		if err != nil {
			return nil, err
		}
		return []*autograd.Variable{out}, nil
	}
}

func single(dims ...int64) [][]int64 { return [][]int64{dims} }

func TestComputeAutogradDifferentialCoverage(t *testing.T) {
	x := tensorOf(t, []float64{0.5, 1.2, 2.1, 3.4, 4.2, 5.3}, 2, 3)
	y := tensorOf(t, []float64{1.1, 0.7, 1.9, 2.2, 0.8, 1.4}, 2, 3)
	small := tensorOf(t, []float64{-0.5, 0.25, 1.5}, 3)
	broadcast := tensorOf(t, []float64{0.5, 1.5, 2.5}, 1, 3)
	positive := tensorOf(t, []float64{0.5, 1.2, 2.1, 3.4, 4.2, 5.3}, 2, 3)
	right := tensorOf(t, []float64{1, -2, 0.5, 3, 2, 1}, 3, 2)
	index := intTensorOf(t, []int32{0, 2, 1, 1, 0, 2}, 2, 3)
	scatterIndex := intTensorOf(t, []int32{0, 2}, 2, 1)
	src := tensorOf(t, []float64{7, 8}, 2, 1)
	cond := tensorOf(t, []float64{1, 0, 1, 0, 1, 0}, 2, 3)
	other := tensorOf(t, []float64{-1, -2, -3, -4, -5, -6}, 2, 3)
	splitInput := tensorOf(t, []float64{1, 2, 3, 4, 5, 6}, 3, 2)

	cases := []differentialCase{
		{name: "add", op: compute.OpAdd, inputs: []*tensor.Tensor{x, y}, outputs: single(2, 3), build: binaryBuild(func(tape *autograd.Tape, a, b *autograd.Variable) (*autograd.Variable, error) { return tape.Add(a, b) })},
		{name: "sub", op: compute.OpSub, inputs: []*tensor.Tensor{x, y}, outputs: single(2, 3), build: binaryBuild(func(tape *autograd.Tape, a, b *autograd.Variable) (*autograd.Variable, error) { return tape.Sub(a, b) })},
		{name: "mul", op: compute.OpMul, inputs: []*tensor.Tensor{x, y}, outputs: single(2, 3), build: binaryBuild(func(tape *autograd.Tape, a, b *autograd.Variable) (*autograd.Variable, error) { return tape.Mul(a, b) })},
		{name: "div", op: compute.OpDiv, inputs: []*tensor.Tensor{x, y}, outputs: single(2, 3), build: binaryBuild(func(tape *autograd.Tape, a, b *autograd.Variable) (*autograd.Variable, error) { return tape.Div(a, b) })},
		{name: "add broadcast", op: compute.OpAdd, inputs: []*tensor.Tensor{x, broadcast}, outputs: single(2, 3), build: binaryBuild(func(tape *autograd.Tape, a, b *autograd.Variable) (*autograd.Variable, error) { return tape.Add(a, b) })},
		{name: "neg", op: compute.OpNeg, inputs: []*tensor.Tensor{x}, outputs: single(2, 3), build: unaryBuild(func(tape *autograd.Tape, a *autograd.Variable) (*autograd.Variable, error) { return tape.Neg(a) })},
		{name: "exp", op: compute.OpExp, inputs: []*tensor.Tensor{small}, outputs: single(3), build: unaryBuild(func(tape *autograd.Tape, a *autograd.Variable) (*autograd.Variable, error) { return tape.Exp(a) })},
		{name: "log", op: compute.OpLog, inputs: []*tensor.Tensor{positive}, outputs: single(2, 3), build: unaryBuild(func(tape *autograd.Tape, a *autograd.Variable) (*autograd.Variable, error) { return tape.Log(a) })},
		{name: "relu", op: compute.OpReLU, inputs: []*tensor.Tensor{small}, outputs: single(3), build: unaryBuild(func(tape *autograd.Tape, a *autograd.Variable) (*autograd.Variable, error) { return tape.ReLU(a) })},
		{name: "abs", op: compute.OpAbs, inputs: []*tensor.Tensor{small}, outputs: single(3), build: unaryBuild(func(tape *autograd.Tape, a *autograd.Variable) (*autograd.Variable, error) { return tape.Abs(a) })},
		{name: "sqrt", op: compute.OpSqrt, inputs: []*tensor.Tensor{positive}, outputs: single(2, 3), build: unaryBuild(func(tape *autograd.Tape, a *autograd.Variable) (*autograd.Variable, error) { return tape.Sqrt(a) })},
		{name: "sigmoid", op: compute.OpSigmoid, inputs: []*tensor.Tensor{x}, outputs: single(2, 3), build: unaryBuild(func(tape *autograd.Tape, a *autograd.Variable) (*autograd.Variable, error) { return tape.Sigmoid(a) })},
		{name: "tanh", op: compute.OpTanh, inputs: []*tensor.Tensor{x}, outputs: single(2, 3), build: unaryBuild(func(tape *autograd.Tape, a *autograd.Variable) (*autograd.Variable, error) { return tape.Tanh(a) })},
		{name: "gt", op: compute.OpGt, inputs: []*tensor.Tensor{x, y}, outputs: single(2, 3), build: binaryBuild(func(tape *autograd.Tape, a, b *autograd.Variable) (*autograd.Variable, error) { return tape.Gt(a, b) })},
		{name: "lt", op: compute.OpLt, inputs: []*tensor.Tensor{x, y}, outputs: single(2, 3), build: binaryBuild(func(tape *autograd.Tape, a, b *autograd.Variable) (*autograd.Variable, error) { return tape.Lt(a, b) })},
		{name: "eq", op: compute.OpEq, inputs: []*tensor.Tensor{x, y}, outputs: single(2, 3), build: binaryBuild(func(tape *autograd.Tape, a, b *autograd.Variable) (*autograd.Variable, error) { return tape.Eq(a, b) })},
		{name: "max", op: compute.OpMax, inputs: []*tensor.Tensor{x, y}, outputs: single(2, 3), build: binaryBuild(func(tape *autograd.Tape, a, b *autograd.Variable) (*autograd.Variable, error) { return tape.Max(a, b) })},
		{name: "min", op: compute.OpMin, inputs: []*tensor.Tensor{x, y}, outputs: single(2, 3), build: binaryBuild(func(tape *autograd.Tape, a, b *autograd.Variable) (*autograd.Variable, error) { return tape.Min(a, b) })},
		{name: "sum", op: compute.OpSum, inputs: []*tensor.Tensor{x}, outputs: single(), build: unaryBuild(func(tape *autograd.Tape, a *autograd.Variable) (*autograd.Variable, error) { return tape.Sum(a) })},
		{name: "mean", op: compute.OpMean, inputs: []*tensor.Tensor{x}, outputs: single(), build: unaryBuild(func(tape *autograd.Tape, a *autograd.Variable) (*autograd.Variable, error) { return tape.Mean(a) })},
		{name: "sum_axes", op: compute.OpSumAxes, inputs: []*tensor.Tensor{x}, outputs: single(3), axes: []int{0}, build: unaryBuild(func(tape *autograd.Tape, a *autograd.Variable) (*autograd.Variable, error) {
			return tape.SumAxes(a, []int{0}, false)
		})},
		{name: "mean_axes keepdims", op: compute.OpMeanAxes, inputs: []*tensor.Tensor{x}, outputs: single(1, 3), axes: []int{0}, keepDims: true, build: unaryBuild(func(tape *autograd.Tape, a *autograd.Variable) (*autograd.Variable, error) {
			return tape.MeanAxes(a, []int{0}, true)
		})},
		{name: "matmul", op: compute.OpMatMul, inputs: []*tensor.Tensor{x, right}, outputs: single(2, 2), build: binaryBuild(func(tape *autograd.Tape, a, b *autograd.Variable) (*autograd.Variable, error) {
			return tape.MatMul(a, b)
		})},
		{name: "concat", op: compute.OpConcat, inputs: []*tensor.Tensor{x, x}, outputs: single(4, 3), axes: []int{0}, build: func(tape *autograd.Tape, vs []*autograd.Variable) ([]*autograd.Variable, error) {
			out, err := tape.Concat(vs, 0)
			return []*autograd.Variable{out}, err
		}},
		{name: "stack", op: compute.OpStack, inputs: []*tensor.Tensor{x, x}, outputs: single(2, 2, 3), axes: []int{0}, build: func(tape *autograd.Tape, vs []*autograd.Variable) ([]*autograd.Variable, error) {
			out, err := tape.Stack(vs, 0)
			return []*autograd.Variable{out}, err
		}},
		{name: "split", op: compute.OpSplit, inputs: []*tensor.Tensor{splitInput}, outputs: [][]int64{{1, 2}, {2, 2}}, axes: []int{0}, build: func(tape *autograd.Tape, vs []*autograd.Variable) ([]*autograd.Variable, error) {
			return tape.Split(vs[0], 0, []int64{1, 2})
		}},
		{name: "where", op: compute.OpWhere, inputs: []*tensor.Tensor{cond, x, other}, outputs: single(2, 3), build: func(tape *autograd.Tape, vs []*autograd.Variable) ([]*autograd.Variable, error) {
			out, err := tape.Where(vs[0], vs[1], vs[2])
			return []*autograd.Variable{out}, err
		}},
		{name: "gather", op: compute.OpGather, inputs: []*tensor.Tensor{x, index}, outputs: single(2, 3), axes: []int{1}, build: binaryBuild(func(tape *autograd.Tape, a, b *autograd.Variable) (*autograd.Variable, error) {
			return tape.Gather(a, b, 1)
		})},
		{name: "scatter", op: compute.OpScatter, inputs: []*tensor.Tensor{x, scatterIndex, src}, outputs: single(2, 3), axes: []int{1}, build: func(tape *autograd.Tape, vs []*autograd.Variable) ([]*autograd.Variable, error) {
			out, err := tape.Scatter(vs[0], vs[1], vs[2], 1)
			return []*autograd.Variable{out}, err
		}},
	}
	for _, tc := range cases {
		tc := tc
		t.Run(tc.name, func(t *testing.T) {
			runDifferential(t, tc)
		})
	}
}
