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

func TestT43DeclaredOpSupportEntries(t *testing.T) {
	m := DefaultCPUCoverage()
	ops := []string{OpAdd, OpSub, OpMul, OpDiv, OpNeg, OpExp, OpLog, OpReLU, OpAbs, OpSqrt, OpSigmoid, OpTanh, OpGt, OpLt, OpEq, OpMax, OpMin, OpSum, OpMean, OpSumAxes, OpMeanAxes, OpMatMul, OpConcat, OpStack, OpSplit, OpWhere, OpGather, OpScatter}
	for _, op := range ops {
		for _, dt := range []dtype.DType{dtype.Float32, dtype.Float64} {
			e, ok := m.Lookup(op, dt, tensor.LayoutContiguous, BackendReference)
			if !ok || e.Status != CoverageCPUReference {
				t.Fatalf("missing reference entry for %s/%s", op, dt)
			}
		}
	}
}

func TestT43UnaryAcceptance(t *testing.T) {
	ctx := context.Background()
	b := NewReferenceCPUBackend()
	type tc struct {
		op   string
		in   []float64
		want []float64
	}
	cases := []tc{
		{OpNeg, []float64{1, -2, 0}, []float64{-1, 2, 0}},
		{OpAbs, []float64{-1, 2, 0}, []float64{1, 2, 0}},
		{OpExp, []float64{0, 1}, []float64{1, math.Exp(1)}},
		{OpLog, []float64{1, math.E}, []float64{0, 1}},
		{OpSqrt, []float64{4, 9}, []float64{2, 3}},
		{OpReLU, []float64{-1, 0, 2}, []float64{0, 0, 2}},
		{OpSigmoid, []float64{0}, []float64{0.5}},
		{OpTanh, []float64{0}, []float64{0}},
	}
	for _, c := range cases {
		for _, dt := range []dtype.DType{dtype.Float32, dtype.Float64} {
			in := floatArgDT(t, dt, c.in, int64(len(c.in)))
			out := outputArgDT(t, dt, int64(len(c.want)))
			if err := Run(ctx, b, KernelSpec{Operation: c.op, DType: dt, Layout: tensor.LayoutContiguous}, Invocation{Inputs: []Argument{in}, Outputs: []Argument{out}}); err != nil {
				t.Fatalf("%s %v: %v", c.op, dt, err)
			}
			tol, _ := DefaultTolerance(c.op, dt)
			for i, w := range c.want {
				got, err := readFloat(out, int64(i), dt)
				if err != nil {
					t.Fatal(err)
				}
				if !tol.Close(got, w) {
					t.Fatalf("%s %v i=%d got=%v want=%v", c.op, dt, i, got, w)
				}
			}
		}
	}
	// domain/overflow behavior (IEEE-754 reference semantics)
	in := floatArg(t, []float64{-1, 0}, 2)
	out := outputArg(t, 2)
	if err := Run(ctx, b, KernelSpec{Operation: OpLog, DType: dtype.Float64, Layout: tensor.LayoutContiguous}, Invocation{Inputs: []Argument{in}, Outputs: []Argument{out}}); err != nil {
		t.Fatal(err)
	}
	g0, _ := readFloat(out, 0, dtype.Float64)
	g1, _ := readFloat(out, 1, dtype.Float64)
	if !math.IsNaN(g0) || !math.IsInf(g1, -1) {
		t.Fatalf("log domain got=%v,%v", g0, g1)
	}
	// invalid input / layout / dtype
	badOut := outputArg(t, 1)
	if err := Run(ctx, b, KernelSpec{Operation: OpNeg, DType: dtype.Float64, Layout: tensor.LayoutContiguous}, Invocation{Inputs: []Argument{{}}, Outputs: []Argument{badOut}}); err == nil {
		t.Fatal("expected error")
	}
	strided := makeStridedOut(t)
	if err := Run(ctx, b, KernelSpec{Operation: OpNeg, DType: dtype.Float64, Layout: tensor.LayoutContiguous}, Invocation{Inputs: []Argument{floatArg(t, []float64{1, 2, 3, 4}, 4)}, Outputs: []Argument{strided}}); err == nil {
		t.Fatal("expected layout rejection")
	}
	intA, intO := makeInt32Arg(t)
	if err := Run(ctx, b, KernelSpec{Operation: OpNeg, DType: dtype.Int32, Layout: tensor.LayoutContiguous}, Invocation{Inputs: []Argument{intA}, Outputs: []Argument{intO}}); err == nil {
		t.Fatal("expected dtype rejection")
	}
}

func TestT43BinaryAcceptance(t *testing.T) {
	ctx := context.Background()
	b := NewReferenceCPUBackend()
	for _, dt := range []dtype.DType{dtype.Float32, dtype.Float64} {
		a := floatArgDT(t, dt, []float64{1, 2, 3}, 3)
		bv := floatArgDT(t, dt, []float64{4, 5, 6}, 3)
		out := outputArgDT(t, dt, 3)
		check := func(op string, want []float64) {
			t.Helper()
			if err := Run(ctx, b, KernelSpec{Operation: op, DType: dt, Layout: tensor.LayoutContiguous}, Invocation{Inputs: []Argument{a, bv}, Outputs: []Argument{out}}); err != nil {
				t.Fatalf("%s %v: %v", op, dt, err)
			}
			tol, _ := DefaultTolerance(op, dt)
			for i, w := range want {
				got, err := readFloat(out, int64(i), dt)
				if err != nil {
					t.Fatal(err)
				}
				if !tol.Close(got, w) {
					t.Fatalf("%s %v i=%d got=%v want=%v", op, dt, i, got, w)
				}
			}
		}
		check(OpAdd, []float64{5, 7, 9})
		check(OpSub, []float64{-3, -3, -3})
		check(OpMul, []float64{4, 10, 18})
		check(OpDiv, []float64{0.25, 0.4, 0.5})
		check(OpMax, []float64{4, 5, 6})
		check(OpMin, []float64{1, 2, 3})
		check(OpGt, []float64{0, 0, 0})
		check(OpLt, []float64{1, 1, 1})
		check(OpEq, []float64{0, 0, 0})
	}
	// broadcast positive
	a := floatArg(t, []float64{1, 2, 3}, 1, 3)
	bv := floatArg(t, []float64{10, 20}, 2, 1)
	out := outputArg(t, 2, 3)
	if err := Run(ctx, b, KernelSpec{Operation: OpMul, DType: dtype.Float64, Layout: tensor.LayoutContiguous}, Invocation{Inputs: []Argument{a, bv}, Outputs: []Argument{out}}); err != nil {
		t.Fatal(err)
	}
	got := readFixture(t, out, 6)
	want := []float64{10, 20, 30, 20, 40, 60}
	for i := range want {
		if got[i] != want[i] {
			t.Fatalf("broadcast mul i=%d got=%v want=%v", i, got[i], want[i])
		}
	}
	// div by zero IEEE-754
	z := floatArg(t, []float64{1, 0}, 2)
	zz := floatArg(t, []float64{0, 0}, 2)
	outz := outputArg(t, 2)
	if err := Run(ctx, b, KernelSpec{Operation: OpDiv, DType: dtype.Float64, Layout: tensor.LayoutContiguous}, Invocation{Inputs: []Argument{z, zz}, Outputs: []Argument{outz}}); err != nil {
		t.Fatal(err)
	}
	g0, _ := readFloat(outz, 0, dtype.Float64)
	g1, _ := readFloat(outz, 1, dtype.Float64)
	if !math.IsInf(g0, 1) || !math.IsNaN(g1) {
		t.Fatalf("div zero got=%v,%v", g0, g1)
	}
	// shape mismatch
	bad := outputArg(t, 2)
	err := Run(ctx, b, KernelSpec{Operation: OpAdd, DType: dtype.Float64, Layout: tensor.LayoutContiguous}, Invocation{Inputs: []Argument{floatArg(t, []float64{1, 2}, 2), floatArg(t, []float64{1, 2, 3}, 3)}, Outputs: []Argument{bad}})
	if !errors.Is(err, errs.ErrUnsupportedBackend) {
		t.Fatalf("shape mismatch err=%v", err)
	}
}

func TestT43ReductionAcceptance(t *testing.T) {
	ctx := context.Background()
	b := NewReferenceCPUBackend()
	for _, dt := range []dtype.DType{dtype.Float32, dtype.Float64} {
		in := floatArgDT(t, dt, []float64{1, 2, 3, 4}, 4)
		outS := outputArgDT(t, dt)
		if err := Run(ctx, b, KernelSpec{Operation: OpSum, DType: dt, Layout: tensor.LayoutContiguous}, Invocation{Inputs: []Argument{in}, Outputs: []Argument{outS}}); err != nil {
			t.Fatal(err)
		}
		gs, _ := readFloat(outS, 0, dt)
		if math.Abs(gs-10) > 1e-4 {
			t.Fatalf("sum got=%v", gs)
		}
		outM := outputArgDT(t, dt)
		if err := Run(ctx, b, KernelSpec{Operation: OpMean, DType: dt, Layout: tensor.LayoutContiguous}, Invocation{Inputs: []Argument{in}, Outputs: []Argument{outM}}); err != nil {
			t.Fatal(err)
		}
		gm, _ := readFloat(outM, 0, dt)
		if math.Abs(gm-2.5) > 1e-4 {
			t.Fatalf("mean got=%v", gm)
		}
	}
	// empty mean
	empty := floatArg(t, []float64{}, 0)
	out := outputArg(t)
	if err := Run(ctx, b, KernelSpec{Operation: OpMean, DType: dtype.Float64, Layout: tensor.LayoutContiguous}, Invocation{Inputs: []Argument{empty}, Outputs: []Argument{out}}); !errors.Is(err, errs.ErrInvalidArgument) {
		t.Fatalf("empty mean err=%v", err)
	}
	// axes
	in := floatArg(t, []float64{1, 2, 3, 4, 5, 6}, 2, 3)
	outAx := outputArg(t, 3)
	if err := Run(ctx, b, KernelSpec{Operation: OpSumAxes, DType: dtype.Float64, Layout: tensor.LayoutContiguous, Axes: []int{0}}, Invocation{Inputs: []Argument{in}, Outputs: []Argument{outAx}}); err != nil {
		t.Fatal(err)
	}
	got := readFixture(t, outAx, 3)
	want := []float64{5, 7, 9}
	for i := range want {
		if got[i] != want[i] {
			t.Fatalf("sum_axes got=%v want=%v", got, want)
		}
	}
}

func TestT43MatMulAcceptance(t *testing.T) {
	ctx := context.Background()
	b := NewReferenceCPUBackend()
	for _, dt := range []dtype.DType{dtype.Float32, dtype.Float64} {
		a := floatArgDT(t, dt, []float64{1, 2, 3, 4, 5, 6}, 2, 3)
		bm := floatArgDT(t, dt, []float64{7, 8, 9, 10, 11, 12}, 3, 2)
		out := outputArgDT(t, dt, 2, 2)
		if err := Run(ctx, b, KernelSpec{Operation: OpMatMul, DType: dt, Layout: tensor.LayoutContiguous}, Invocation{Inputs: []Argument{a, bm}, Outputs: []Argument{out}}); err != nil {
			t.Fatal(err)
		}
		want := []float64{58, 64, 139, 154}
		tol, _ := DefaultTolerance(OpMatMul, dt)
		for i, w := range want {
			got, err := readFloat(out, int64(i), dt)
			if err != nil {
				t.Fatal(err)
			}
			if !tol.Close(got, w) {
				t.Fatalf("matmul %v i=%d got=%v want=%v", dt, i, got, w)
			}
		}
	}
	// shape mismatch
	a := floatArg(t, []float64{1, 2, 3, 4}, 2, 2)
	bm := floatArg(t, []float64{1, 2, 3, 4, 5, 6}, 3, 2)
	out := outputArg(t, 2, 2)
	if err := Run(ctx, b, KernelSpec{Operation: OpMatMul, DType: dtype.Float64, Layout: tensor.LayoutContiguous}, Invocation{Inputs: []Argument{a, bm}, Outputs: []Argument{out}}); !errors.Is(err, errs.ErrUnsupportedBackend) {
		t.Fatalf("matmul mismatch err=%v", err)
	}
}

func makeStridedOut(t *testing.T) Argument {
	t.Helper()
	sh, err := shape.New(2, 2)
	if err != nil {
		t.Fatal(err)
	}
	meta, err := tensor.NewStridedMetadata(dtype.Float64, sh, []int64{2, 1})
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

func makeInt32Arg(t *testing.T) (Argument, Argument) {
	t.Helper()
	sh, err := shape.New(2)
	if err != nil {
		t.Fatal(err)
	}
	meta, err := tensor.NewMetadata(dtype.Int32, sh)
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
	a := Argument{Metadata: meta, Storage: s}
	return a, a
}

func TestT43ShapeIndexMaskOps(t *testing.T) {
	ctx := context.Background()
	b := NewReferenceCPUBackend()

	// concat axis 0
	a := floatArg(t, []float64{1, 2, 3, 4}, 2, 2)
	c := floatArg(t, []float64{5, 6}, 1, 2)
	outCat := outputArg(t, 3, 2)
	if err := Run(ctx, b, KernelSpec{Operation: OpConcat, DType: dtype.Float64, Layout: tensor.LayoutContiguous, Axes: []int{0}}, Invocation{Inputs: []Argument{a, c}, Outputs: []Argument{outCat}}); err != nil {
		t.Fatal(err)
	}
	gotCat := readFixture(t, outCat, 6)
	wantCat := []float64{1, 2, 3, 4, 5, 6}
	for i := range wantCat {
		if gotCat[i] != wantCat[i] {
			t.Fatalf("concat got=%v want=%v", gotCat, wantCat)
		}
	}

	// stack axis 0
	s1 := floatArg(t, []float64{1, 2}, 2)
	s2 := floatArg(t, []float64{3, 4}, 2)
	outStack := outputArg(t, 2, 2)
	if err := Run(ctx, b, KernelSpec{Operation: OpStack, DType: dtype.Float64, Layout: tensor.LayoutContiguous, Axes: []int{0}}, Invocation{Inputs: []Argument{s1, s2}, Outputs: []Argument{outStack}}); err != nil {
		t.Fatal(err)
	}
	gotStack := readFixture(t, outStack, 4)
	wantStack := []float64{1, 2, 3, 4}
	for i := range wantStack {
		if gotStack[i] != wantStack[i] {
			t.Fatalf("stack got=%v want=%v", gotStack, wantStack)
		}
	}

	// split axis 0
	inSplit := floatArg(t, []float64{1, 2, 3, 4, 5, 6}, 3, 2)
	o1 := outputArg(t, 1, 2)
	o2 := outputArg(t, 2, 2)
	if err := Run(ctx, b, KernelSpec{Operation: OpSplit, DType: dtype.Float64, Layout: tensor.LayoutContiguous, Axes: []int{0}}, Invocation{Inputs: []Argument{inSplit}, Outputs: []Argument{o1, o2}}); err != nil {
		t.Fatal(err)
	}
	if g := readFixture(t, o1, 2); g[0] != 1 || g[1] != 2 {
		t.Fatalf("split o1=%v", g)
	}
	if g := readFixture(t, o2, 4); g[0] != 3 || g[3] != 6 {
		t.Fatalf("split o2=%v", g)
	}

	// where
	cond := floatArg(t, []float64{1, 0, 0, 1}, 4)
	x := floatArg(t, []float64{10, 20, 30, 40}, 4)
	y := floatArg(t, []float64{-1, -2, -3, -4}, 4)
	outW := outputArg(t, 4)
	if err := Run(ctx, b, KernelSpec{Operation: OpWhere, DType: dtype.Float64, Layout: tensor.LayoutContiguous}, Invocation{Inputs: []Argument{cond, x, y}, Outputs: []Argument{outW}}); err != nil {
		t.Fatal(err)
	}
	gotW := readFixture(t, outW, 4)
	wantW := []float64{10, -2, -3, 40}
	for i := range wantW {
		if gotW[i] != wantW[i] {
			t.Fatalf("where got=%v want=%v", gotW, wantW)
		}
	}

	// invalid: concat shape mismatch
	badOut := outputArg(t, 2, 2)
	if err := Run(ctx, b, KernelSpec{Operation: OpConcat, DType: dtype.Float64, Layout: tensor.LayoutContiguous, Axes: []int{0}}, Invocation{Inputs: []Argument{a, c}, Outputs: []Argument{badOut}}); !errors.Is(err, errs.ErrUnsupportedBackend) {
		t.Fatalf("concat mismatch err=%v", err)
	}
}

func TestT43GatherScatter(t *testing.T) {
	ctx := context.Background()
	b := NewReferenceCPUBackend()

	// gather: data [2,3], index [2,2] along axis 1
	data := floatArg(t, []float64{1, 2, 3, 4, 5, 6}, 2, 3)
	idxT, err := tensor.From([]int32{0, 2, 1, 0}, 2, 2)
	if err != nil {
		t.Fatal(err)
	}
	defer idxT.Close()
	idxMeta, err := idxT.Metadata()
	if err != nil {
		t.Fatal(err)
	}
	idxStore, _, err := idxT.Storage()
	if err != nil {
		t.Fatal(err)
	}
	idxArg := Argument{Metadata: idxMeta, Storage: idxStore}
	out := outputArg(t, 2, 2)
	if err := Run(ctx, b, KernelSpec{Operation: OpGather, DType: dtype.Float64, Layout: tensor.LayoutContiguous, Axes: []int{1}}, Invocation{Inputs: []Argument{data, idxArg}, Outputs: []Argument{out}}); err != nil {
		t.Fatal(err)
	}
	got := readFixture(t, out, 4)
	want := []float64{1, 3, 5, 4}
	for i := range want {
		if got[i] != want[i] {
			t.Fatalf("gather got=%v want=%v", got, want)
		}
	}

	// scatter: data [2,3], index [2,2], src [2,2] along axis 1
	src := floatArg(t, []float64{10, 30, 50, 40}, 2, 2)
	outS := outputArg(t, 2, 3)
	if err := Run(ctx, b, KernelSpec{Operation: OpScatter, DType: dtype.Float64, Layout: tensor.LayoutContiguous, Axes: []int{1}}, Invocation{Inputs: []Argument{data, idxArg, src}, Outputs: []Argument{outS}}); err != nil {
		t.Fatal(err)
	}
	gotS := readFixture(t, outS, 6)
	wantS := []float64{10, 2, 30, 40, 50, 6}
	for i := range wantS {
		if gotS[i] != wantS[i] {
			t.Fatalf("scatter got=%v want=%v", gotS, wantS)
		}
	}
}
