package compute

import (
	"context"
	"errors"
	"math"
	"testing"

	"github.com/adhitiad/gotorch/src/dtype"
	"github.com/adhitiad/gotorch/src/errs"
	"github.com/adhitiad/gotorch/src/shape"
	"github.com/adhitiad/gotorch/src/storage"
	"github.com/adhitiad/gotorch/src/tensor"
)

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
