package autograd

import (
	"context"
	"errors"
	"math"
	"reflect"
	"testing"

	"github.com/adhitiad/gotorch/src/dtype"
	"github.com/adhitiad/gotorch/src/errs"
	"github.com/adhitiad/gotorch/src/tensor"
)

func TestBackwardAddMulSumAndSnapshotOwnership(t *testing.T) {
	input, err := tensor.From([]float64{1, 2, 3}, 3)
	if err != nil {
		t.Fatal(err)
	}
	defer input.Close()

	tape := NewTape()
	defer tape.Close()
	x, err := tape.NewVariable(input, true)
	if err != nil {
		t.Fatal(err)
	}

	// Mutating the caller's tensor must not alter the value captured by the tape.
	if err := tensor.Write(input, []float64{10, 20, 30}); err != nil {
		t.Fatal(err)
	}
	squared, err := tape.Mul(x, x)
	if err != nil {
		t.Fatal(err)
	}
	shifted, err := tape.Add(squared, x)
	if err != nil {
		t.Fatal(err)
	}
	loss, err := tape.Sum(shifted)
	if err != nil {
		t.Fatal(err)
	}
	if err := tape.Backward(context.Background(), loss); err != nil {
		t.Fatal(err)
	}

	gradient, err := x.Grad()
	if err != nil {
		t.Fatal(err)
	}
	defer gradient.Close()
	got, err := tensor.Read[float64](gradient)
	if err != nil {
		t.Fatal(err)
	}
	if !reflect.DeepEqual(got, []float64{3, 5, 7}) {
		t.Fatalf("gradient = %v, want [3 5 7]", got)
	}
}

func TestBackwardAccumulatesAndZeroGradClears(t *testing.T) {
	input, err := tensor.From([]float32{1, 2}, 2)
	if err != nil {
		t.Fatal(err)
	}
	defer input.Close()
	tape := NewTape()
	defer tape.Close()
	x, err := tape.NewVariable(input, true)
	if err != nil {
		t.Fatal(err)
	}
	squared, err := tape.Mul(x, x)
	if err != nil {
		t.Fatal(err)
	}
	loss, err := tape.Sum(squared)
	if err != nil {
		t.Fatal(err)
	}

	for i := 0; i < 2; i++ {
		if err := tape.Backward(context.Background(), loss); err != nil {
			t.Fatal(err)
		}
	}
	gradient, err := x.Grad()
	if err != nil {
		t.Fatal(err)
	}
	got, err := tensor.Read[float32](gradient)
	_ = gradient.Close()
	if err != nil {
		t.Fatal(err)
	}
	if !reflect.DeepEqual(got, []float32{4, 8}) {
		t.Fatalf("accumulated gradient = %v, want [4 8]", got)
	}

	if err := tape.ZeroGrad(x); err != nil {
		t.Fatal(err)
	}
	if _, err := x.Grad(); !errors.Is(err, errs.ErrNoGradient) {
		t.Fatalf("Grad after ZeroGrad = %v, want ErrNoGradient", err)
	}
	if err := tape.Backward(context.Background(), loss); err != nil {
		t.Fatal(err)
	}
	gradient, err = x.Grad()
	if err != nil {
		t.Fatal(err)
	}
	got, err = tensor.Read[float32](gradient)
	_ = gradient.Close()
	if err != nil || !reflect.DeepEqual(got, []float32{2, 4}) {
		t.Fatalf("gradient after zero and backward = %v, %v", got, err)
	}
}

func TestSharedSubgraphAccumulatesBothPaths(t *testing.T) {
	input, err := tensor.From([]float64{2, 3}, 2)
	if err != nil {
		t.Fatal(err)
	}
	defer input.Close()
	tape := NewTape()
	defer tape.Close()
	x, err := tape.NewVariable(input, true)
	if err != nil {
		t.Fatal(err)
	}
	squared, err := tape.Mul(x, x)
	if err != nil {
		t.Fatal(err)
	}
	doubled, err := tape.Add(squared, squared)
	if err != nil {
		t.Fatal(err)
	}
	loss, err := tape.Sum(doubled)
	if err != nil {
		t.Fatal(err)
	}
	if err := tape.Backward(context.Background(), loss); err != nil {
		t.Fatal(err)
	}
	gradient, err := x.Grad()
	if err != nil {
		t.Fatal(err)
	}
	defer gradient.Close()
	got, err := tensor.Read[float64](gradient)
	if err != nil || !reflect.DeepEqual(got, []float64{8, 12}) {
		t.Fatalf("shared-subgraph gradient = %v, %v", got, err)
	}
}

func TestForwardJVP(t *testing.T) {
	input, _ := tensor.From([]float64{1, 2}, 2)
	defer input.Close()
	seed, _ := tensor.From([]float64{3, 4}, 2)
	defer seed.Close()

	tape := NewTape()
	defer tape.Close()
	x, err := tape.NewVariable(input, true)
	if err != nil {
		t.Fatal(err)
	}
	squared, err := tape.Mul(x, x)
	if err != nil {
		t.Fatal(err)
	}
	output, err := tape.Add(squared, x)
	if err != nil {
		t.Fatal(err)
	}
	tangent, err := tape.JVP(context.Background(), output, map[*Variable]*tensor.Tensor{x: seed})
	if err != nil {
		t.Fatal(err)
	}
	defer tangent.Close()
	got, err := tensor.Read[float64](tangent)
	if err != nil || !reflect.DeepEqual(got, []float64{9, 20}) {
		t.Fatalf("JVP = %v, %v; want [9 20]", got, err)
	}
}

func TestCustomOperationRegistrationAndApply(t *testing.T) {
	tape := NewTape()
	defer tape.Close()
	operation := Operation{
		Name: "scale_two",
		Backward: func(_ context.Context, upstream *tensor.Tensor, _ []*tensor.Tensor, _ *tensor.Tensor) ([]*tensor.Tensor, error) {
			values, err := tensor.Read[float64](upstream)
			if err != nil {
				return nil, err
			}
			for i := range values {
				values[i] *= 2
			}
			gradient, err := tensor.From(values, int64(len(values)))
			return []*tensor.Tensor{gradient}, err
		},
		Forward: func(_ context.Context, _ []*tensor.Tensor, tangents []*tensor.Tensor, _ *tensor.Tensor) (*tensor.Tensor, error) {
			values, err := tensor.Read[float64](tangents[0])
			if err != nil {
				return nil, err
			}
			for i := range values {
				values[i] *= 2
			}
			return tensor.From(values, int64(len(values)))
		},
	}
	if err := tape.RegisterOperation(operation); err != nil {
		t.Fatal(err)
	}
	if err := tape.RegisterOperation(operation); !errors.Is(err, errs.ErrOperationAlreadyRegistered) {
		t.Fatalf("duplicate registration = %v", err)
	}

	input, _ := tensor.From([]float64{2, 5}, 2)
	defer input.Close()
	x, err := tape.NewVariable(input, true)
	if err != nil {
		t.Fatal(err)
	}
	output, _ := tensor.From([]float64{4, 10}, 2)
	defer output.Close()
	y, err := tape.Apply("scale_two", []*Variable{x}, output)
	if err != nil {
		t.Fatal(err)
	}
	loss, err := tape.Sum(y)
	if err != nil {
		t.Fatal(err)
	}
	if err := tape.Backward(context.Background(), loss); err != nil {
		t.Fatal(err)
	}
	gradient, err := x.Grad()
	if err != nil {
		t.Fatal(err)
	}
	defer gradient.Close()
	got, err := tensor.Read[float64](gradient)
	if err != nil || !reflect.DeepEqual(got, []float64{2, 2}) {
		t.Fatalf("custom VJP = %v, %v", got, err)
	}
}

func TestFiniteDifferenceGradientCheck(t *testing.T) {
	input, err := tensor.From([]float64{1.5, -2}, 2)
	if err != nil {
		t.Fatal(err)
	}
	defer input.Close()

	result, err := CheckGradient(context.Background(), input, func(_ context.Context, tape *Tape, x *Variable) (*Variable, error) {
		squared, err := tape.Mul(x, x)
		if err != nil {
			return nil, err
		}
		shifted, err := tape.Add(squared, x)
		if err != nil {
			return nil, err
		}
		return tape.Sum(shifted)
	}, GradientCheckOptions{})
	if err != nil {
		t.Fatal(err)
	}
	if !result.Passed || result.CheckedElements != 2 {
		t.Fatalf("gradient check result = %+v", result)
	}
}

func TestBackwardCancellationAndGradientSeedValidation(t *testing.T) {
	input, _ := tensor.From([]float32{1, 2}, 2)
	defer input.Close()
	tape := NewTape()
	defer tape.Close()
	x, err := tape.NewVariable(input, true)
	if err != nil {
		t.Fatal(err)
	}
	loss, err := tape.Sum(x)
	if err != nil {
		t.Fatal(err)
	}
	cancelled, cancel := context.WithCancel(context.Background())
	cancel()
	if err := tape.Backward(cancelled, loss); !errors.Is(err, context.Canceled) {
		t.Fatalf("cancelled Backward = %v", err)
	}
	if _, err := x.Grad(); !errors.Is(err, errs.ErrNoGradient) {
		t.Fatalf("gradient after cancelled Backward = %v", err)
	}
	wrongSeed, _ := tensor.From([]float32{1, 1}, 2)
	defer wrongSeed.Close()
	if err := tape.BackwardWithGradient(context.Background(), loss, wrongSeed); !errors.Is(err, errs.ErrGradientShapeMismatch) {
		t.Fatalf("wrong seed = %v", err)
	}
	if err := tape.Backward(context.Background(), loss); err != nil {
		t.Fatal(err)
	}
}

func TestTapeReleaseInvalidatesVariables(t *testing.T) {
	input, _ := tensor.From([]float32{1}, 1)
	defer input.Close()
	tape := NewTape()
	variable, err := tape.NewVariable(input, true)
	if err != nil {
		t.Fatal(err)
	}
	if tape.NodeCount() != 1 {
		t.Fatalf("NodeCount = %d, want 1", tape.NodeCount())
	}
	if err := tape.Close(); err != nil {
		t.Fatal(err)
	}
	if _, err := variable.Value(); !errors.Is(err, errs.ErrInvalidArgument) {
		t.Fatalf("Value after Tape.Close = %v", err)
	}
	if err := tape.Close(); err != nil {
		t.Fatalf("repeated Tape.Close = %v", err)
	}
}

func TestRejectsNonFloatingRequiresGrad(t *testing.T) {
	integer, _ := tensor.From([]int32{1}, 1)
	defer integer.Close()
	tape := NewTape()
	defer tape.Close()
	if _, err := tape.NewVariable(integer, true); !errors.Is(err, errs.ErrUnsupportedDType) {
		t.Fatalf("integer requires-grad = %v", err)
	}
	floating, _ := tensor.From([]float32{1}, 1)
	defer floating.Close()
	if _, err := tape.NewVariable(floating, false); err != nil {
		t.Fatalf("non-grad float variable: %v", err)
	}
	if !dtype.Float32.IsFloat() {
		t.Fatal("test dtype invariant failed")
	}
}

func TestDetachCreatesLeafWithoutHistory(t *testing.T) {
	input, err := tensor.From([]float32{1, 2}, 2)
	if err != nil {
		t.Fatal(err)
	}
	defer input.Close()
	tape := NewTape()
	defer tape.Close()
	x, err := tape.NewVariable(input, true)
	if err != nil {
		t.Fatal(err)
	}
	squared, err := tape.Mul(x, x)
	if err != nil {
		t.Fatal(err)
	}
	detached, err := squared.Detach()
	if err != nil {
		t.Fatal(err)
	}
	if detached.RequiresGrad() {
		t.Fatal("detached variable must not require grad")
	}
	loss, err := tape.Sum(detached)
	if err != nil {
		t.Fatal(err)
	}
	if err := tape.Backward(context.Background(), loss); !errors.Is(err, errs.ErrNoGradient) {
		t.Fatalf("backward on detached loss = %v, want ErrNoGradient", err)
	}
	if _, err := x.Grad(); !errors.Is(err, errs.ErrNoGradient) {
		t.Fatalf("original gradient after detached backward = %v, want ErrNoGradient", err)
	}
}

func TestBackwardFailureDoesNotCommitPartialGradients(t *testing.T) {
	input, err := tensor.From([]float32{1, 2}, 2)
	if err != nil {
		t.Fatal(err)
	}
	defer input.Close()
	tape := NewTape()
	defer tape.Close()
	x, err := tape.NewVariable(input, true)
	if err != nil {
		t.Fatal(err)
	}
	squared, err := tape.Mul(x, x)
	if err != nil {
		t.Fatal(err)
	}
	loss, err := tape.Sum(squared)
	if err != nil {
		t.Fatal(err)
	}
	if err := tape.Backward(context.Background(), loss); err != nil {
		t.Fatal(err)
	}
	before, err := x.Grad()
	if err != nil {
		t.Fatal(err)
	}
	defer before.Close()
	beforeVals, err := tensor.Read[float32](before)
	if err != nil {
		t.Fatal(err)
	}

	failTape := NewTape()
	defer failTape.Close()
	if err := failTape.RegisterOperation(Operation{
		Name: "fail_backward",
		Backward: func(context.Context, *tensor.Tensor, []*tensor.Tensor, *tensor.Tensor) ([]*tensor.Tensor, error) {
			return nil, errors.New("boom")
		},
	}); err != nil {
		t.Fatal(err)
	}
	y, err := failTape.NewVariable(input, true)
	if err != nil {
		t.Fatal(err)
	}
	y2, err := failTape.Mul(y, y)
	if err != nil {
		t.Fatal(err)
	}
	out, err := y2.Value()
	if err != nil {
		t.Fatal(err)
	}
	defer out.Close()
	failed, err := failTape.Apply("fail_backward", []*Variable{y2}, out)
	if err != nil {
		t.Fatal(err)
	}
	failedLoss, err := failTape.Sum(failed)
	if err != nil {
		t.Fatal(err)
	}
	if err := failTape.Backward(context.Background(), failedLoss); err == nil {
		t.Fatal("expected backward failure")
	}
	if _, err := y.Grad(); !errors.Is(err, errs.ErrNoGradient) {
		t.Fatalf("y grad after failed backward = %v, want ErrNoGradient", err)
	}
	if _, err := y2.Grad(); !errors.Is(err, errs.ErrNoGradient) {
		t.Fatalf("y2 grad after failed backward = %v, want ErrNoGradient", err)
	}

	_ = beforeVals
}

func TestSubDivNegExpLogBackward(t *testing.T) {
	ctx := context.Background()
	tape := NewTape()
	defer tape.Close()
	xv, _ := tensor.From([]float64{1, 2, 4}, 3)
	yv, _ := tensor.From([]float64{2, 1, 2}, 3)
	defer xv.Close()
	defer yv.Close()
	x, err := tape.NewVariable(xv, true)
	if err != nil {
		t.Fatal(err)
	}
	y, err := tape.NewVariable(yv, true)
	if err != nil {
		t.Fatal(err)
	}
	s, err := tape.Sub(x, y)
	if err != nil {
		t.Fatal(err)
	}
	sumS, err := tape.Sum(s)
	if err != nil {
		t.Fatal(err)
	}
	if err := tape.Backward(ctx, sumS); err != nil {
		t.Fatal(err)
	}
	gx, _ := x.Grad()
	gy, _ := y.Grad()
	defer gx.Close()
	defer gy.Close()
	gxv, _ := tensor.Read[float64](gx)
	gyv, _ := tensor.Read[float64](gy)
	if !reflect.DeepEqual(gxv, []float64{1, 1, 1}) || !reflect.DeepEqual(gyv, []float64{-1, -1, -1}) {
		t.Fatalf("sub grads = %v %v", gxv, gyv)
	}

	tape2 := NewTape()
	defer tape2.Close()
	x2, _ := tape2.NewVariable(xv, true)
	y2, _ := tape2.NewVariable(yv, true)
	d, err := tape2.Div(x2, y2)
	if err != nil {
		t.Fatal(err)
	}
	sumD, err := tape2.Sum(d)
	if err != nil {
		t.Fatal(err)
	}
	if err := tape2.Backward(ctx, sumD); err != nil {
		t.Fatal(err)
	}
	gx2, _ := x2.Grad()
	gy2, _ := y2.Grad()
	defer gx2.Close()
	defer gy2.Close()
	gx2v, _ := tensor.Read[float64](gx2)
	gy2v, _ := tensor.Read[float64](gy2)
	wantGX := []float64{0.5, 1, 0.5}
	wantGY := []float64{-0.25, -2, -1}
	for i := range wantGX {
		if math.Abs(gx2v[i]-wantGX[i]) > 1e-12 || math.Abs(gy2v[i]-wantGY[i]) > 1e-12 {
			t.Fatalf("div grads = %v %v", gx2v, gy2v)
		}
	}
}

func TestDivZeroAndLogDomainIEEE754(t *testing.T) {
	tape := NewTape()
	defer tape.Close()
	xv, _ := tensor.From([]float64{1, 2}, 2)
	zv, _ := tensor.From([]float64{0, 0}, 2)
	nv, _ := tensor.From([]float64{1, -1, 0}, 3)
	defer xv.Close()
	defer zv.Close()
	defer nv.Close()
	x, _ := tape.NewVariable(xv, true)
	z, _ := tape.NewVariable(zv, true)
	n, _ := tape.NewVariable(nv, true)

	d, err := tape.Div(x, z)
	if err != nil {
		t.Fatal(err)
	}
	dVal, err := d.Value()
	if err != nil {
		t.Fatal(err)
	}
	defer dVal.Close()
	dv, err := tensor.Read[float64](dVal)
	if err != nil {
		t.Fatal(err)
	}
	if !math.IsInf(dv[0], 1) || !math.IsInf(dv[1], 1) {
		t.Fatalf("div by zero got=%v", dv)
	}

	l, err := tape.Log(n)
	if err != nil {
		t.Fatal(err)
	}
	lVal, err := l.Value()
	if err != nil {
		t.Fatal(err)
	}
	defer lVal.Close()
	lv, err := tensor.Read[float64](lVal)
	if err != nil {
		t.Fatal(err)
	}
	if lv[0] != 0 || !math.IsNaN(lv[1]) || !math.IsInf(lv[2], -1) {
		t.Fatalf("log domain got=%v", lv)
	}
}

func TestNegExpLogBackward(t *testing.T) {
	ctx := context.Background()
	tape := NewTape()
	defer tape.Close()
	xv, _ := tensor.From([]float64{0, 1, 2}, 3)
	defer xv.Close()
	x, _ := tape.NewVariable(xv, true)
	n, err := tape.Neg(x)
	if err != nil {
		t.Fatal(err)
	}
	s, _ := tape.Sum(n)
	if err := tape.Backward(ctx, s); err != nil {
		t.Fatal(err)
	}
	g, _ := x.Grad()
	defer g.Close()
	gv, _ := tensor.Read[float64](g)
	if !reflect.DeepEqual(gv, []float64{-1, -1, -1}) {
		t.Fatalf("neg grad = %v", gv)
	}

	tape2 := NewTape()
	defer tape2.Close()
	x2, _ := tape2.NewVariable(xv, true)
	e, _ := tape2.Exp(x2)
	se, _ := tape2.Sum(e)
	if err := tape2.Backward(ctx, se); err != nil {
		t.Fatal(err)
	}
	ge, _ := x2.Grad()
	defer ge.Close()
	gev, _ := tensor.Read[float64](ge)
	for i, want := range []float64{1, math.Exp(1), math.Exp(2)} {
		if math.Abs(gev[i]-want) > 1e-12 {
			t.Fatalf("exp grad = %v", gev)
		}
	}

	tape3 := NewTape()
	defer tape3.Close()
	xv2, _ := tensor.From([]float64{1, 2, 4}, 3)
	defer xv2.Close()
	x3, _ := tape3.NewVariable(xv2, true)
	l, _ := tape3.Log(x3)
	sl, _ := tape3.Sum(l)
	if err := tape3.Backward(ctx, sl); err != nil {
		t.Fatal(err)
	}
	gl, _ := x3.Grad()
	defer gl.Close()
	glv, _ := tensor.Read[float64](gl)
	for i, want := range []float64{1, 0.5, 0.25} {
		if math.Abs(glv[i]-want) > 1e-12 {
			t.Fatalf("log grad = %v", glv)
		}
	}
}

func TestScalarTensorBroadcastAddMul(t *testing.T) {
	ctx := context.Background()
	tape := NewTape()
	defer tape.Close()
	xv, _ := tensor.From([]float64{1, 2, 3}, 3)
	sv, err := tensor.From([]float64{2})
	if err != nil {
		t.Fatal(err)
	}
	// make rank-0 scalar
	scalar, err := tensor.From([]float64{2})
	if err != nil {
		t.Fatal(err)
	}
	_ = sv
	defer xv.Close()
	defer scalar.Close()
	x, _ := tape.NewVariable(xv, true)
	s, _ := tape.NewVariable(scalar, true)
	y, err := tape.Mul(x, s)
	if err != nil {
		t.Fatalf("Mul scalar: %v", err)
	}
	loss, _ := tape.Sum(y)
	if err := tape.Backward(ctx, loss); err != nil {
		t.Fatalf("Backward: %v", err)
	}
	gx, _ := x.Grad()
	gs, _ := s.Grad()
	defer gx.Close()
	defer gs.Close()
	gxv, _ := tensor.Read[float64](gx)
	gsv, _ := tensor.Read[float64](gs)
	if !reflect.DeepEqual(gxv, []float64{2, 2, 2}) {
		t.Fatalf("gx = %v", gxv)
	}
	if !reflect.DeepEqual(gsv, []float64{6}) {
		t.Fatalf("gs = %v", gsv)
	}
}

func TestMeanAndAxisReductions(t *testing.T) {
	ctx := context.Background()
	tape := NewTape()
	defer tape.Close()
	xv, _ := tensor.From([]float64{1, 2, 3, 4, 5, 6}, 2, 3)
	defer xv.Close()
	x, _ := tape.NewVariable(xv, true)
	m, err := tape.Mean(x)
	if err != nil {
		t.Fatal(err)
	}
	if err := tape.Backward(ctx, m); err != nil {
		t.Fatal(err)
	}
	g, _ := x.Grad()
	defer g.Close()
	gv, _ := tensor.Read[float64](g)
	for _, v := range gv {
		if math.Abs(v-1.0/6.0) > 1e-12 {
			t.Fatalf("mean grad = %v", gv)
		}
	}

	tape2 := NewTape()
	defer tape2.Close()
	x2, _ := tape2.NewVariable(xv, true)
	s0, err := tape2.SumAxis(x2, 0, false)
	if err != nil {
		t.Fatal(err)
	}
	ls0, _ := tape2.Sum(s0)
	if err := tape2.Backward(ctx, ls0); err != nil {
		t.Fatal(err)
	}
	g2, _ := x2.Grad()
	defer g2.Close()
	g2v, _ := tensor.Read[float64](g2)
	for _, v := range g2v {
		if math.Abs(v-1.0) > 1e-12 {
			t.Fatalf("sum axis0 grad = %v", g2v)
		}
	}

	tape3 := NewTape()
	defer tape3.Close()
	x3, _ := tape3.NewVariable(xv, true)
	m1, err := tape3.MeanAxis(x3, 1, false)
	if err != nil {
		t.Fatal(err)
	}
	lm1, _ := tape3.Sum(m1)
	if err := tape3.Backward(ctx, lm1); err != nil {
		t.Fatal(err)
	}
	g3, _ := x3.Grad()
	defer g3.Close()
	g3v, _ := tensor.Read[float64](g3)
	for _, v := range g3v {
		if math.Abs(v-1.0/3.0) > 1e-12 {
			t.Fatalf("mean axis1 grad = %v", g3v)
		}
	}
}

func TestMatMulBackward(t *testing.T) {
	ctx := context.Background()
	tape := NewTape()
	defer tape.Close()
	av, _ := tensor.From([]float64{1, 2, 3, 4}, 2, 2)
	bv, _ := tensor.From([]float64{5, 6, 7, 8}, 2, 2)
	defer av.Close()
	defer bv.Close()
	a, _ := tape.NewVariable(av, true)
	b, _ := tape.NewVariable(bv, true)
	c, err := tape.MatMul(a, b)
	if err != nil {
		t.Fatal(err)
	}
	loss, _ := tape.Sum(c)
	if err := tape.Backward(ctx, loss); err != nil {
		t.Fatal(err)
	}
	ga, _ := a.Grad()
	gb, _ := b.Grad()
	defer ga.Close()
	defer gb.Close()
	gav, _ := tensor.Read[float64](ga)
	gbv, _ := tensor.Read[float64](gb)
	// gradA = ones(2,2) @ B^T = [[11,15],[11,15]]
	// gradB = A^T @ ones(2,2) = [[4,4],[6,6]]
	wantA := []float64{11, 15, 11, 15}
	wantB := []float64{4, 4, 6, 6}
	if !reflect.DeepEqual(gav, wantA) {
		t.Fatalf("gradA=%v", gav)
	}
	if !reflect.DeepEqual(gbv, wantB) {
		t.Fatalf("gradB=%v", gbv)
	}
}

func TestReshapeAndTransposeBackward(t *testing.T) {
	ctx := context.Background()
	tape := NewTape()
	defer tape.Close()
	xv, _ := tensor.From([]float64{1, 2, 3, 4, 5, 6}, 2, 3)
	defer xv.Close()
	x, _ := tape.NewVariable(xv, true)
	r, err := tape.Reshape(x, 3, 2)
	if err != nil {
		t.Fatal(err)
	}
	l, _ := tape.Sum(r)
	if err := tape.Backward(ctx, l); err != nil {
		t.Fatal(err)
	}
	g, _ := x.Grad()
	defer g.Close()
	gs, _ := g.Metadata()
	if !reflect.DeepEqual(gs.Shape().Dims(), []int64{2, 3}) {
		t.Fatalf("reshape grad shape=%v", gs.Shape().Dims())
	}

	tape2 := NewTape()
	defer tape2.Close()
	x2, _ := tape2.NewVariable(xv, true)
	tr, err := tape2.Transpose(x2, 1, 0)
	if err != nil {
		t.Fatal(err)
	}
	l2, _ := tape2.Sum(tr)
	if err := tape2.Backward(ctx, l2); err != nil {
		t.Fatal(err)
	}
	g2, _ := x2.Grad()
	defer g2.Close()
	g2v, _ := tensor.Read[float64](g2)
	for _, v := range g2v {
		if math.Abs(v-1) > 1e-12 {
			t.Fatalf("transpose grad=%v", g2v)
		}
	}
	g2s, _ := g2.Metadata()
	if !reflect.DeepEqual(g2s.Shape().Dims(), []int64{2, 3}) {
		t.Fatalf("transpose grad shape=%v", g2s.Shape().Dims())
	}
}
