package compute

import (
	"context"
	"encoding/binary"
	"errors"
	"math"
	"testing"

	"github.com/adhitiad/gotorch/src/dtype"
	"github.com/adhitiad/gotorch/src/errs"
	"github.com/adhitiad/gotorch/src/shape"
	"github.com/adhitiad/gotorch/src/storage"
	"github.com/adhitiad/gotorch/src/tensor"
)

func floatArg(t *testing.T, values []float64, dims ...int64) Argument {
	t.Helper()
	sh, err := shape.New(dims...)
	if err != nil {
		t.Fatal(err)
	}
	meta, err := tensor.NewMetadata(dtype.Float64, sh)
	if err != nil {
		t.Fatal(err)
	}
	size, err := meta.RequiredBytes()
	if err != nil {
		t.Fatal(err)
	}
	s, err := storage.NewHeapAllocator().Allocate(context.Background(), size)
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { _ = s.Release() })
	raw := make([]byte, len(values)*8)
	for i, v := range values {
		binary.LittleEndian.PutUint64(raw[i*8:], math.Float64bits(v))
	}
	if len(raw) > 0 {
		if n, e := s.WriteAt(raw, 0); e != nil || n != len(raw) {
			t.Fatalf("write fixture: %d %v", n, e)
		}
	}
	return Argument{Metadata: meta, Storage: s}
}

func outputArg(t *testing.T, dims ...int64) Argument {
	t.Helper()
	sh, err := shape.New(dims...)
	if err != nil {
		t.Fatal(err)
	}
	meta, err := tensor.NewMetadata(dtype.Float64, sh)
	if err != nil {
		t.Fatal(err)
	}
	size, err := meta.RequiredBytes()
	if err != nil {
		t.Fatal(err)
	}
	s, err := storage.NewHeapAllocator().Allocate(context.Background(), size)
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { _ = s.Release() })
	return Argument{Metadata: meta, Storage: s}
}

func readFixture(t *testing.T, arg Argument, n int) []float64 {
	t.Helper()
	raw := make([]byte, n*8)
	if n > 0 {
		got, err := arg.Storage.ReadAt(raw, 0)
		if err != nil || got != len(raw) {
			t.Fatalf("read fixture: %d %v", got, err)
		}
	}
	out := make([]float64, n)
	for i := range out {
		out[i] = math.Float64frombits(binary.LittleEndian.Uint64(raw[i*8:]))
	}
	return out
}

func TestReferenceElementwiseAndReduction(t *testing.T) {
	backend := NewReferenceCPUBackend()
	a := floatArg(t, []float64{1, 2, 3}, 3)
	b := floatArg(t, []float64{4, 5, 6}, 3)
	out := outputArg(t, 3)
	spec := KernelSpec{Operation: OpMul, DType: dtype.Float64, Layout: tensor.LayoutContiguous}
	if err := Run(context.Background(), backend, spec, Invocation{Inputs: []Argument{a, b}, Outputs: []Argument{out}}); err != nil {
		t.Fatal(err)
	}
	got := readFixture(t, out, 3)
	want := []float64{4, 10, 18}
	for i := range want {
		if got[i] != want[i] {
			t.Fatalf("mul[%d]=%v want %v", i, got[i], want[i])
		}
	}

	scalar := outputArg(t)
	if err := Run(context.Background(), backend, KernelSpec{Operation: OpSum, DType: dtype.Float64, Layout: tensor.LayoutContiguous}, Invocation{Inputs: []Argument{a}, Outputs: []Argument{scalar}}); err != nil {
		t.Fatal(err)
	}
	if got := readFixture(t, scalar, 1)[0]; got != 6 {
		t.Fatalf("sum=%v want 6", got)
	}
}

func TestReferenceMatMul(t *testing.T) {
	backend := NewReferenceCPUBackend()
	a := floatArg(t, []float64{1, 2, 3, 4, 5, 6}, 2, 3)
	b := floatArg(t, []float64{7, 8, 9, 10, 11, 12}, 3, 2)
	out := outputArg(t, 2, 2)
	err := Run(context.Background(), backend, KernelSpec{Operation: OpMatMul, DType: dtype.Float64, Layout: tensor.LayoutContiguous}, Invocation{Inputs: []Argument{a, b}, Outputs: []Argument{out}})
	if err != nil {
		t.Fatal(err)
	}
	got := readFixture(t, out, 4)
	want := []float64{58, 64, 139, 154}
	for i := range want {
		if got[i] != want[i] {
			t.Fatalf("matmul[%d]=%v want %v", i, got[i], want[i])
		}
	}
}

func TestReferenceRejectsInvalidShapesAndEmptyMean(t *testing.T) {
	backend := NewReferenceCPUBackend()
	a := floatArg(t, []float64{}, 0)
	out := outputArg(t)
	err := Run(context.Background(), backend, KernelSpec{Operation: OpMean, DType: dtype.Float64, Layout: tensor.LayoutContiguous}, Invocation{Inputs: []Argument{a}, Outputs: []Argument{out}})
	if !errors.Is(err, errs.ErrInvalidArgument) {
		t.Fatalf("mean empty: %v", err)
	}
}

func TestReferenceEdgeCasesEmptyScalarZeroDim(t *testing.T) {
	backend := NewReferenceCPUBackend()
	ctx := context.Background()

	// Rank-0 scalar (one element) element-wise: add, sub, mul, div, neg.
	scalarA := floatArg(t, []float64{3.5})
	scalarB := floatArg(t, []float64{2.0})
	scalarOut := outputArg(t)
	for _, op := range []string{OpAdd, OpSub, OpMul, OpDiv} {
		spec := KernelSpec{Operation: op, DType: dtype.Float64, Layout: tensor.LayoutContiguous}
		if err := Run(ctx, backend, spec, Invocation{Inputs: []Argument{scalarA, scalarB}, Outputs: []Argument{scalarOut}}); err != nil {
			t.Fatalf("%s scalar: %v", op, err)
		}
	}
	negOut := outputArg(t)
	if err := Run(ctx, backend, KernelSpec{Operation: OpNeg, DType: dtype.Float64, Layout: tensor.LayoutContiguous}, Invocation{Inputs: []Argument{scalarA}, Outputs: []Argument{negOut}}); err != nil {
		t.Fatalf("neg scalar: %v", err)
	}

	// Zero-sized dimension: [0, 3] has numel 0; element-wise ops are no-ops.
	empty2D := floatArg(t, []float64{}, 0, 3)
	empty2DB := floatArg(t, []float64{}, 0, 3)
	empty2DOut := outputArg(t, 0, 3)
	for _, op := range []string{OpAdd, OpSub, OpMul, OpDiv} {
		spec := KernelSpec{Operation: op, DType: dtype.Float64, Layout: tensor.LayoutContiguous}
		if err := Run(ctx, backend, spec, Invocation{Inputs: []Argument{empty2D, empty2DB}, Outputs: []Argument{empty2DOut}}); err != nil {
			t.Fatalf("%s empty 2D: %v", op, err)
		}
	}

	// Sum of empty tensor = 0.
	emptySumOut := outputArg(t)
	if err := Run(ctx, backend, KernelSpec{Operation: OpSum, DType: dtype.Float64, Layout: tensor.LayoutContiguous}, Invocation{Inputs: []Argument{empty2D}, Outputs: []Argument{emptySumOut}}); err != nil {
		t.Fatalf("sum empty: %v", err)
	}
	if got := readFixture(t, emptySumOut, 1)[0]; got != 0 {
		t.Fatalf("sum empty=%v want 0", got)
	}

	// Mean of empty tensor must fail.
	emptyMeanOut := outputArg(t)
	if err := Run(ctx, backend, KernelSpec{Operation: OpMean, DType: dtype.Float64, Layout: tensor.LayoutContiguous}, Invocation{Inputs: []Argument{empty2D}, Outputs: []Argument{emptyMeanOut}}); !errors.Is(err, errs.ErrInvalidArgument) {
		t.Fatalf("mean empty: %v, want ErrInvalidArgument", err)
	}

	// matmul with zero-sized inner dimension: [2,0] @ [0,3] = [2,3] zeros.
	zeroInnerA := floatArg(t, []float64{}, 2, 0)
	zeroInnerB := floatArg(t, []float64{}, 0, 3)
	zeroInnerOut := outputArg(t, 2, 3)
	if err := Run(ctx, backend, KernelSpec{Operation: OpMatMul, DType: dtype.Float64, Layout: tensor.LayoutContiguous}, Invocation{Inputs: []Argument{zeroInnerA, zeroInnerB}, Outputs: []Argument{zeroInnerOut}}); err != nil {
		t.Fatalf("matmul zero inner: %v", err)
	}
	zeroGot := readFixture(t, zeroInnerOut, 6)
	for i, v := range zeroGot {
		if v != 0 {
			t.Fatalf("matmul zero inner[%d]=%v want 0", i, v)
		}
	}
}

func TestReferenceEdgeCasesShapeMismatchAndUnsupportedDType(t *testing.T) {
	backend := NewReferenceCPUBackend()
	ctx := context.Background()

	a3 := floatArg(t, []float64{1, 2, 3}, 3)
	a4 := floatArg(t, []float64{1, 2, 3, 4}, 4)
	out := outputArg(t, 3)

	// Shape mismatch between two inputs: Supports returns false, Run maps to ErrUnsupportedBackend.
	spec := KernelSpec{Operation: OpAdd, DType: dtype.Float64, Layout: tensor.LayoutContiguous}
	if err := Run(ctx, backend, spec, Invocation{Inputs: []Argument{a3, a4}, Outputs: []Argument{out}}); !errors.Is(err, errs.ErrUnsupportedBackend) {
		t.Fatalf("add shape mismatch: %v, want ErrUnsupportedBackend", err)
	}

	// Output shape must match input shape.
	outWrong := outputArg(t, 4)
	if err := Run(ctx, backend, spec, Invocation{Inputs: []Argument{a3, a3}, Outputs: []Argument{outWrong}}); !errors.Is(err, errs.ErrUnsupportedBackend) {
		t.Fatalf("add output shape mismatch: %v, want ErrUnsupportedBackend", err)
	}

	// matmul inner dimension mismatch.
	matA := floatArg(t, []float64{1, 2, 3, 4}, 2, 2)
	matBad := floatArg(t, []float64{1, 2, 3, 4, 5, 6}, 3, 2)
	matOut := outputArg(t, 2, 2)
	specMM := KernelSpec{Operation: OpMatMul, DType: dtype.Float64, Layout: tensor.LayoutContiguous}
	if err := Run(ctx, backend, specMM, Invocation{Inputs: []Argument{matA, matBad}, Outputs: []Argument{matOut}}); !errors.Is(err, errs.ErrUnsupportedBackend) {
		t.Fatalf("matmul inner mismatch: %v, want ErrUnsupportedBackend", err)
	}

	// Unsupported dtype must be rejected everywhere.
	sh, _ := shape.New(3)
	intMeta, _ := tensor.NewMetadata(dtype.Int32, sh)
	intSize, _ := intMeta.RequiredBytes()
	intStorage, _ := storage.NewHeapAllocator().Allocate(ctx, intSize)
	intArg := Argument{Metadata: intMeta, Storage: intStorage}
	defer intStorage.Release()
	intOut := Argument{Metadata: intMeta, Storage: intStorage}
	for _, op := range []string{OpAdd, OpSub, OpMul, OpDiv, OpNeg, OpExp, OpLog, OpReLU, OpAbs, OpSqrt, OpSigmoid, OpTanh, OpGt, OpLt, OpEq, OpMax, OpMin, OpSum, OpMean, OpSumAxes, OpMeanAxes, OpMatMul, OpConcat, OpStack, OpSplit, OpWhere, OpGather, OpScatter} {
		spec := KernelSpec{Operation: op, DType: dtype.Int32, Layout: tensor.LayoutContiguous}
		if backend.Supports(spec, Invocation{Inputs: []Argument{intArg}, Outputs: []Argument{intOut}}) {
			t.Fatalf("%s int32 unexpectedly supported", op)
		}
	}

	// Bool is not differentiable/computable by reference.
	boolMeta, _ := tensor.NewMetadata(dtype.Bool, sh)
	boolSize, _ := boolMeta.RequiredBytes()
	boolStorage, _ := storage.NewHeapAllocator().Allocate(ctx, boolSize)
	boolArg := Argument{Metadata: boolMeta, Storage: boolStorage}
	defer boolStorage.Release()
	boolOut := Argument{Metadata: boolMeta, Storage: boolStorage}
	if backend.Supports(KernelSpec{Operation: OpAdd, DType: dtype.Bool, Layout: tensor.LayoutContiguous}, Invocation{Inputs: []Argument{boolArg, boolArg}, Outputs: []Argument{boolOut}}) {
		t.Fatal("bool add unexpectedly supported")
	}
}

func TestReferenceEdgeCasesNaNInf(t *testing.T) {
	backend := NewReferenceCPUBackend()
	ctx := context.Background()

	a := floatArg(t, []float64{math.NaN(), math.Inf(1), math.Inf(-1), 0, 1}, 5)
	b := floatArg(t, []float64{1, 2, 3, 4, 5}, 5)
	out := outputArg(t, 5)

	// NaN propagates through element-wise ops (binary ops use a and b; unary ops use only a).
	binaryOps := []string{OpAdd, OpSub, OpMul, OpDiv}
	unaryOps := []string{OpNeg, OpExp, OpLog, OpReLU}
	for _, op := range binaryOps {
		spec := KernelSpec{Operation: op, DType: dtype.Float64, Layout: tensor.LayoutContiguous}
		if err := Run(ctx, backend, spec, Invocation{Inputs: []Argument{a, b}, Outputs: []Argument{out}}); err != nil {
			t.Fatalf("%s NaN input: %v", op, err)
		}
		got := readFixture(t, out, 5)
		if !math.IsNaN(got[0]) {
			t.Fatalf("%s index0: got=%v want NaN", op, got[0])
		}
	}
	for _, op := range unaryOps {
		spec := KernelSpec{Operation: op, DType: dtype.Float64, Layout: tensor.LayoutContiguous}
		if err := Run(ctx, backend, spec, Invocation{Inputs: []Argument{a}, Outputs: []Argument{out}}); err != nil {
			t.Fatalf("%s NaN input: %v", op, err)
		}
		got := readFixture(t, out, 5)
		if !math.IsNaN(got[0]) {
			t.Fatalf("%s index0: got=%v want NaN", op, got[0])
		}
	}

	// Inf arithmetic follows IEEE-754.
	infA := floatArg(t, []float64{math.Inf(1), math.Inf(-1)}, 2)
	infB := floatArg(t, []float64{1, 2}, 2)
	infOut := outputArg(t, 2)
	if err := Run(ctx, backend, KernelSpec{Operation: OpAdd, DType: dtype.Float64, Layout: tensor.LayoutContiguous}, Invocation{Inputs: []Argument{infA, infB}, Outputs: []Argument{infOut}}); err != nil {
		t.Fatalf("add Inf: %v", err)
	}
	infGot := readFixture(t, infOut, 2)
	if !math.IsInf(infGot[0], 1) || !math.IsInf(infGot[1], -1) {
		t.Fatalf("add Inf=[%v %v] want [+Inf -Inf]", infGot[0], infGot[1])
	}

	// log of negative = NaN, log of zero = -Inf.
	logA := floatArg(t, []float64{-1, 0, 1}, 3)
	logOut := outputArg(t, 3)
	if err := Run(ctx, backend, KernelSpec{Operation: OpLog, DType: dtype.Float64, Layout: tensor.LayoutContiguous}, Invocation{Inputs: []Argument{logA}, Outputs: []Argument{logOut}}); err != nil {
		t.Fatalf("log: %v", err)
	}
	logGot := readFixture(t, logOut, 3)
	if !math.IsNaN(logGot[0]) {
		t.Fatalf("log(-1)=%v want NaN", logGot[0])
	}
	if !math.IsInf(logGot[1], -1) {
		t.Fatalf("log(0)=%v want -Inf", logGot[1])
	}
	if logGot[2] != 0 {
		t.Fatalf("log(1)=%v want 0", logGot[2])
	}
}

func TestReferenceReductionOrderDeterminism(t *testing.T) {
	backend := NewReferenceCPUBackend()
	ctx := context.Background()

	// Same values summed twice must be bitwise identical (deterministic order).
	values := make([]float64, 1000)
	for i := range values {
		values[i] = (float64(i) - 500) * 1e-3
	}
	a := floatArg(t, values, 1000)
	sum1 := outputArg(t)
	sum2 := outputArg(t)
	if err := Run(ctx, backend, KernelSpec{Operation: OpSum, DType: dtype.Float64, Layout: tensor.LayoutContiguous}, Invocation{Inputs: []Argument{a}, Outputs: []Argument{sum1}}); err != nil {
		t.Fatal(err)
	}
	if err := Run(ctx, backend, KernelSpec{Operation: OpSum, DType: dtype.Float64, Layout: tensor.LayoutContiguous}, Invocation{Inputs: []Argument{a}, Outputs: []Argument{sum2}}); err != nil {
		t.Fatal(err)
	}
	if got1, got2 := readFixture(t, sum1, 1)[0], readFixture(t, sum2, 1)[0]; got1 != got2 {
		t.Fatalf("sum determinism: %v != %v", got1, got2)
	}

	// float64 accumulation for reduction preserves small values (not float32 rounding).
	// At 1e8, float32 ULP is ~12 so adding 1 is lost; float64 ULP is ~2e-8 so 1 is kept.
	large := floatArg(t, []float64{1e8, 1, -1e8}, 3)
	largeOut := outputArg(t)
	if err := Run(ctx, backend, KernelSpec{Operation: OpSum, DType: dtype.Float64, Layout: tensor.LayoutContiguous}, Invocation{Inputs: []Argument{large}, Outputs: []Argument{largeOut}}); err != nil {
		t.Fatal(err)
	}
	if got := readFixture(t, largeOut, 1)[0]; got != 1 {
		t.Fatalf("sum [1e8, 1, -1e8]=%v want 1 (float64 accumulation)", got)
	}
}

func TestRegistryDispatchAndDuplicateNames(t *testing.T) {
	registry := NewRegistry()
	if err := registry.Register(NewReferenceCPUBackend()); err != nil {
		t.Fatal(err)
	}
	if err := registry.Register(NewReferenceCPUBackend()); !errors.Is(err, errs.ErrInvalidState) {
		t.Fatalf("duplicate: %v", err)
	}
	a := floatArg(t, []float64{2}, 1)
	out := outputArg(t, 1)
	call := Invocation{Inputs: []Argument{a}, Outputs: []Argument{out}}
	spec := KernelSpec{Operation: OpNeg, DType: dtype.Float64, Layout: tensor.LayoutContiguous}
	selected, err := registry.Select(spec, call)
	if err != nil {
		t.Fatal(err)
	}
	if selected.Name() != "purego-reference" {
		t.Fatalf("selected %q", selected.Name())
	}
	if err := registry.Execute(context.Background(), spec, call); err != nil {
		t.Fatal(err)
	}
	if got := readFixture(t, out, 1)[0]; got != -2 {
		t.Fatalf("neg=%v", got)
	}
}

func TestReferenceRejectsUnsupportedDType(t *testing.T) {
	backend := NewReferenceCPUBackend()
	sh, _ := shape.New(1)
	meta, _ := tensor.NewMetadata(dtype.Int32, sh)
	arg := Argument{Metadata: meta, Storage: &testStorage{size: 4}}
	if backend.Supports(KernelSpec{Operation: OpNeg, DType: dtype.Int32, Layout: tensor.LayoutContiguous}, Invocation{Inputs: []Argument{arg}, Outputs: []Argument{arg}}) {
		t.Fatal("int32 unexpectedly supported")
	}
}

type closableTestBackend struct {
	testBackend
	name       string
	closeCalls int
	closeErr   error
}

func (b *closableTestBackend) Name() string {
	if b.name != "" {
		return b.name
	}
	return b.testBackend.Name()
}

func (b *closableTestBackend) Close() error {
	b.closeCalls++
	return b.closeErr
}

func TestRegistryCloseOwnsBackendLifecycle(t *testing.T) {
	registry := NewRegistry()
	backend := &closableTestBackend{}
	if err := registry.Register(backend); err != nil {
		t.Fatal(err)
	}
	if err := registry.Close(); err != nil {
		t.Fatal(err)
	}
	if backend.closeCalls != 1 {
		t.Fatalf("close calls=%d, want 1", backend.closeCalls)
	}
	if names := registry.Backends(); names != nil {
		t.Fatalf("backends after close = %v, want nil", names)
	}
	if err := registry.Close(); err != nil {
		t.Fatalf("second close: %v", err)
	}
	if backend.closeCalls != 1 {
		t.Fatalf("close calls after repeated Close=%d, want 1", backend.closeCalls)
	}
	if err := registry.Register(NewReferenceCPUBackend()); !errors.Is(err, errs.ErrInvalidState) {
		t.Fatalf("register after close: %v", err)
	}
	input := floatArg(t, []float64{1}, 1)
	output := outputArg(t, 1)
	spec := KernelSpec{Operation: OpNeg, DType: dtype.Float64, Layout: tensor.LayoutContiguous}
	call := Invocation{Inputs: []Argument{input}, Outputs: []Argument{output}}
	if _, err := registry.Select(spec, call); !errors.Is(err, errs.ErrInvalidState) {
		t.Fatalf("select after close: %v", err)
	}
	if err := registry.Execute(context.Background(), spec, call); !errors.Is(err, errs.ErrInvalidState) {
		t.Fatalf("execute after close: %v", err)
	}
}

func TestRegistryCloseAggregatesBackendErrors(t *testing.T) {
	firstErr := errors.New("first close failure")
	secondErr := errors.New("second close failure")
	registry := NewRegistry()
	first := &closableTestBackend{name: "first", closeErr: firstErr}
	second := &closableTestBackend{name: "second", closeErr: secondErr}
	if err := registry.Register(first); err != nil {
		t.Fatal(err)
	}
	if err := registry.Register(second); err != nil {
		t.Fatal(err)
	}
	err := registry.Close()
	if !errors.Is(err, firstErr) || !errors.Is(err, secondErr) {
		t.Fatalf("close error=%v, want both backend failures", err)
	}
	if first.closeCalls != 1 || second.closeCalls != 1 {
		t.Fatalf("close calls first=%d second=%d, want 1 each", first.closeCalls, second.closeCalls)
	}
	if names := registry.Backends(); names != nil {
		t.Fatalf("backends after failed close = %v, want nil", names)
	}
	if err := registry.Close(); !errors.Is(err, firstErr) || !errors.Is(err, secondErr) {
		t.Fatalf("second close error=%v, want cached backend failures", err)
	}
	if first.closeCalls != 1 || second.closeCalls != 1 {
		t.Fatalf("close calls after second Close first=%d second=%d, want 1 each", first.closeCalls, second.closeCalls)
	}
}

func TestReferenceExpectedValuesCoreOps(t *testing.T) {
	backend := NewReferenceCPUBackend()
	ctx := context.Background()
	closeTo := func(got, want, tol float64) bool { return math.Abs(got-want) <= tol }

	a := floatArg(t, []float64{1, 2, 3, 4}, 4)
	b := floatArg(t, []float64{4, 3, 2, 1}, 4)
	out := outputArg(t, 4)
	run := func(op string, inputs []Argument) {
		t.Helper()
		spec := KernelSpec{Operation: op, DType: dtype.Float64, Layout: tensor.LayoutContiguous}
		if err := Run(ctx, backend, spec, Invocation{Inputs: inputs, Outputs: []Argument{out}}); err != nil {
			t.Fatalf("%s: %v", op, err)
		}
	}

	run(OpAdd, []Argument{a, b})
	for i, want := range []float64{5, 5, 5, 5} {
		if got := readFixture(t, out, 4)[i]; got != want {
			t.Fatalf("add[%d]=%v want %v", i, got, want)
		}
	}

	run(OpSub, []Argument{a, b})
	for i, want := range []float64{-3, -1, 1, 3} {
		if got := readFixture(t, out, 4)[i]; got != want {
			t.Fatalf("sub[%d]=%v want %v", i, got, want)
		}
	}

	run(OpDiv, []Argument{a, b})
	divWant := []float64{0.25, 2.0 / 3.0, 1.5, 4.0}
	for i, want := range divWant {
		if got := readFixture(t, out, 4)[i]; !closeTo(got, want, 1e-12) {
			t.Fatalf("div[%d]=%v want %v", i, got, want)
		}
	}

	run(OpNeg, []Argument{a})
	for i, want := range []float64{-1, -2, -3, -4} {
		if got := readFixture(t, out, 4)[i]; got != want {
			t.Fatalf("neg[%d]=%v want %v", i, got, want)
		}
	}

	expIn := floatArg(t, []float64{0, 1, -1, 2}, 4)
	run(OpExp, []Argument{expIn})
	expWant := []float64{1, math.Exp(1), math.Exp(-1), math.Exp(2)}
	for i, want := range expWant {
		if got := readFixture(t, out, 4)[i]; !closeTo(got, want, 1e-12) {
			t.Fatalf("exp[%d]=%v want %v", i, got, want)
		}
	}

	logIn := floatArg(t, []float64{1, math.E, 10, 0.5}, 4)
	run(OpLog, []Argument{logIn})
	logWant := []float64{0, 1, math.Log(10), math.Log(0.5)}
	for i, want := range logWant {
		if got := readFixture(t, out, 4)[i]; !closeTo(got, want, 1e-12) {
			t.Fatalf("log[%d]=%v want %v", i, got, want)
		}
	}

	reluIn := floatArg(t, []float64{-2, -0.5, 0, 3}, 4)
	run(OpReLU, []Argument{reluIn})
	for i, want := range []float64{0, 0, 0, 3} {
		if got := readFixture(t, out, 4)[i]; got != want {
			t.Fatalf("relu[%d]=%v want %v", i, got, want)
		}
	}

	meanIn := floatArg(t, []float64{1, 2, 3, 4}, 4)
	meanOut := outputArg(t)
	if err := Run(ctx, backend, KernelSpec{Operation: OpMean, DType: dtype.Float64, Layout: tensor.LayoutContiguous}, Invocation{Inputs: []Argument{meanIn}, Outputs: []Argument{meanOut}}); err != nil {
		t.Fatalf("mean: %v", err)
	}
	if got := readFixture(t, meanOut, 1)[0]; got != 2.5 {
		t.Fatalf("mean=%v want 2.5", got)
	}
}

func TestReferenceParallelMatchesSerial(t *testing.T) {
	serial := NewReferenceCPUBackend()
	parallel := NewReferenceCPUBackendWithWorkers(4)
	ctx := context.Background()
	for _, dt := range []dtype.DType{dtype.Float32, dtype.Float64} {
		a := floatArgDT(t, dt, []float64{1, 2, 3, 4, 5, 6, 7, 8}, 4, 2)
		b := floatArgDT(t, dt, []float64{8, 7, 6, 5, 4, 3, 2, 1}, 4, 2)
		outS := outputArgDT(t, dt, 4, 2)
		outP := outputArgDT(t, dt, 4, 2)
		spec := KernelSpec{Operation: OpAdd, DType: dt, Layout: tensor.LayoutContiguous}
		callS := Invocation{Inputs: []Argument{a, b}, Outputs: []Argument{outS}}
		callP := Invocation{Inputs: []Argument{a, b}, Outputs: []Argument{outP}}
		if err := Run(ctx, serial, spec, callS); err != nil {
			t.Fatal(err)
		}
		if err := Run(ctx, parallel, spec, callP); err != nil {
			t.Fatal(err)
		}
		for i := int64(0); i < 8; i++ {
			gs, err := readFloat(outS, i, dt)
			if err != nil {
				t.Fatal(err)
			}
			gp, err := readFloat(outP, i, dt)
			if err != nil {
				t.Fatal(err)
			}
			if gs != gp {
				t.Fatalf("dt=%s i=%d serial=%v parallel=%v", dt, i, gs, gp)
			}
		}

		mA := floatArgDT(t, dt, []float64{1, 2, 3, 4, 5, 6}, 2, 3)
		mB := floatArgDT(t, dt, []float64{7, 8, 9, 10, 11, 12}, 3, 2)
		mS := outputArgDT(t, dt, 2, 2)
		mP := outputArgDT(t, dt, 2, 2)
		mSpec := KernelSpec{Operation: OpMatMul, DType: dt, Layout: tensor.LayoutContiguous}
		if err := Run(ctx, serial, mSpec, Invocation{Inputs: []Argument{mA, mB}, Outputs: []Argument{mS}}); err != nil {
			t.Fatal(err)
		}
		if err := Run(ctx, parallel, mSpec, Invocation{Inputs: []Argument{mA, mB}, Outputs: []Argument{mP}}); err != nil {
			t.Fatal(err)
		}
		for i := int64(0); i < 4; i++ {
			gs, err := readFloat(mS, i, dt)
			if err != nil {
				t.Fatal(err)
			}
			gp, err := readFloat(mP, i, dt)
			if err != nil {
				t.Fatal(err)
			}
			if gs != gp {
				t.Fatalf("matmul dt=%s i=%d serial=%v parallel=%v", dt, i, gs, gp)
			}
		}
	}
}

func floatArgDT(t *testing.T, dt dtype.DType, values []float64, dims ...int64) Argument {
	t.Helper()
	sh, err := shape.New(dims...)
	if err != nil {
		t.Fatal(err)
	}
	meta, err := tensor.NewMetadata(dt, sh)
	if err != nil {
		t.Fatal(err)
	}
	size, err := meta.RequiredBytes()
	if err != nil {
		t.Fatal(err)
	}
	s, err := storage.NewHeapAllocator().Allocate(context.Background(), size)
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { _ = s.Release() })
	arg := Argument{Metadata: meta, Storage: s}
	for i, v := range values {
		if err := writeFloat(arg, int64(i), dt, v); err != nil {
			t.Fatal(err)
		}
	}
	return arg
}

func outputArgDT(t *testing.T, dt dtype.DType, dims ...int64) Argument {
	t.Helper()
	sh, err := shape.New(dims...)
	if err != nil {
		t.Fatal(err)
	}
	meta, err := tensor.NewMetadata(dt, sh)
	if err != nil {
		t.Fatal(err)
	}
	size, err := meta.RequiredBytes()
	if err != nil {
		t.Fatal(err)
	}
	s, err := storage.NewHeapAllocator().Allocate(context.Background(), size)
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { _ = s.Release() })
	return Argument{Metadata: meta, Storage: s}
}

func TestReferenceParallelConfigurableWorkers(t *testing.T) {
	policy := ExecutionPolicy{GoWorkers: 2, BLASThreads: 1}
	if err := policy.Validate(); err != nil {
		t.Fatal(err)
	}
	b, err := NewReferenceCPUBackendWithPolicy(policy)
	if err != nil {
		t.Fatal(err)
	}
	ctx := context.Background()
	a := floatArgDT(t, dtype.Float32, []float64{1, 2, 3, 4, 5, 6, 7, 8}, 8)
	out := outputArgDT(t, dtype.Float32, 8)
	spec := KernelSpec{Operation: OpNeg, DType: dtype.Float32, Layout: tensor.LayoutContiguous}
	if err := Run(ctx, b, spec, Invocation{Inputs: []Argument{a}, Outputs: []Argument{out}}); err != nil {
		t.Fatal(err)
	}
	for i, want := range []float64{-1, -2, -3, -4, -5, -6, -7, -8} {
		got, err := readFloat(out, int64(i), dtype.Float32)
		if err != nil {
			t.Fatal(err)
		}
		if got != want {
			t.Fatalf("i=%d got=%v want=%v", i, got, want)
		}
	}
}

func TestReferenceErrorIdentity(t *testing.T) {
	backend := NewReferenceCPUBackend()
	ctx := context.Background()
	a := floatArg(t, []float64{1, 2}, 2)
	badOut := outputArg(t, 3) // shape mismatch
	err := Run(ctx, backend, KernelSpec{Operation: OpAdd, DType: dtype.Float64, Layout: tensor.LayoutContiguous}, Invocation{Inputs: []Argument{a, a}, Outputs: []Argument{badOut}})
	if !errors.Is(err, errs.ErrUnsupportedBackend) {
		t.Fatalf("shape mismatch err=%v", err)
	}

	_, err = NewReferenceCPUBackendWithPolicy(ExecutionPolicy{GoWorkers: 0, BLASThreads: 1})
	if !errors.Is(err, errs.ErrInvalidArgument) {
		t.Fatalf("bad policy err=%v", err)
	}

	meanEmpty := floatArg(t, []float64{}, 0)
	out := outputArg(t)
	err = Run(ctx, backend, KernelSpec{Operation: OpMean, DType: dtype.Float64, Layout: tensor.LayoutContiguous}, Invocation{Inputs: []Argument{meanEmpty}, Outputs: []Argument{out}})
	if !errors.Is(err, errs.ErrInvalidArgument) {
		t.Fatalf("mean empty err=%v", err)
	}
}

func TestReferenceBroadcastBinary(t *testing.T) {
	backend := NewReferenceCPUBackend()
	ctx := context.Background()
	a := floatArg(t, []float64{1, 2, 3}, 1, 3)
	b := floatArg(t, []float64{10, 20}, 2, 1)
	out := outputArg(t, 2, 3)
	err := Run(ctx, backend, KernelSpec{Operation: OpAdd, DType: dtype.Float64, Layout: tensor.LayoutContiguous}, Invocation{Inputs: []Argument{a, b}, Outputs: []Argument{out}})
	if err != nil {
		t.Fatal(err)
	}
	got := readFixture(t, out, 6)
	want := []float64{11, 12, 13, 21, 22, 23}
	for i := range want {
		if got[i] != want[i] {
			t.Fatalf("i=%d got=%v want=%v all=%v", i, got[i], want[i], got)
		}
	}
}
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
