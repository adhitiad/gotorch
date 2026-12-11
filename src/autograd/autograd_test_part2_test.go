package autograd

import (
	"context"
	"errors"
	"math"
	"reflect"
	"testing"

	"github.com/adhitiad/gotorch/src/errs"
	"github.com/adhitiad/gotorch/src/tensor"
)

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
