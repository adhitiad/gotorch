package compiler

import (
	"context"
	"errors"
	"testing"

	"github.com/adhitiad/gotorch/src/dtype"
	"github.com/adhitiad/gotorch/src/errs"
	"github.com/adhitiad/gotorch/src/tensor"
)

func TestCaptureAddMulReluExecutes(t *testing.T) {
	var a, b, c, out *Value
	g, err := Capture("capture-add-mul-relu", func(t *Tracer) {
		a = t.Input(dtype.Float32, []int64{2, 2})
		b = t.Input(dtype.Float32, []int64{2, 2})
		c = t.Input(dtype.Float32, []int64{2, 2})
		out = t.Output(t.Relu(t.Mul(t.Add(a, b), c)))
	})
	if err != nil {
		t.Fatalf("Capture: %v", err)
	}
	if g.Len() != 4 {
		t.Fatalf("node count = %d, want 4 (add, mul, relu, output)", g.Len())
	}
	if g.ValueLen() != 7 {
		t.Fatalf("value count = %d, want 7 (3 inputs + 4 outputs)", g.ValueLen())
	}
	if out.DType != dtype.Float32 || len(out.Shape) != 2 || out.Shape[0] != 2 || out.Shape[1] != 2 {
		t.Fatalf("output metadata = %v %v, want float32 [2 2]", out.DType, out.Shape)
	}

	aVals := []float32{1, -2, 3, -4}
	bVals := []float32{5, 6, -7, 8}
	cVals := []float32{0.5, -1, 2, 0.25}
	tA, err := tensor.From[float32](aVals, 2, 2)
	if err != nil {
		t.Fatalf("tensor.From a: %v", err)
	}
	tB, err := tensor.From[float32](bVals, 2, 2)
	if err != nil {
		t.Fatalf("tensor.From b: %v", err)
	}
	tC, err := tensor.From[float32](cVals, 2, 2)
	if err != nil {
		t.Fatalf("tensor.From c: %v", err)
	}

	plan, err := NewExecutionPlan(g, nil, 1)
	if err != nil {
		t.Fatalf("NewExecutionPlan: %v", err)
	}
	exec := newReferenceExecutor()
	engine := NewExecutionEngine(plan, exec)
	engine.SetInputValue(a.ID, tA)
	engine.SetInputValue(b.ID, tB)
	engine.SetInputValue(c.ID, tC)
	if err := engine.Run(context.Background(), nil); err != nil {
		t.Fatalf("engine.Run: %v", err)
	}

	compiled, ok := exec.Output(out.ID)
	if !ok {
		t.Fatal("compiled output tensor not found")
	}
	expected := eagerRelu(eagerMul(eagerAdd(aVals, bVals), cVals))
	tExpected, err := tensor.From[float32](expected, 2, 2)
	if err != nil {
		t.Fatalf("tensor.From expected: %v", err)
	}
	if !compareTensors(t, compiled, tExpected, "capture-add-mul-relu") {
		t.Fatal("captured graph output differs from eager reference")
	}
	closeAll(t, tA, tB, tC, tExpected, compiled)
}

func TestCaptureMatMulReluExecutes(t *testing.T) {
	var x, w, out *Value
	g, err := Capture("capture-matmul-relu", func(t *Tracer) {
		x = t.Input(dtype.Float32, []int64{2, 3})
		w = t.Input(dtype.Float32, []int64{3, 2})
		out = t.Output(t.Relu(t.MatMul(x, w)))
	})
	if err != nil {
		t.Fatalf("Capture: %v", err)
	}
	if out.DType != dtype.Float32 || len(out.Shape) != 2 || out.Shape[0] != 2 || out.Shape[1] != 2 {
		t.Fatalf("output metadata = %v %v, want float32 [2 2]", out.DType, out.Shape)
	}

	xVals := []float32{1, 2, 3, 4, 5, 6}
	wVals := []float32{1, -1, 0.5, 2, -2, 1}
	tX, err := tensor.From[float32](xVals, 2, 3)
	if err != nil {
		t.Fatalf("tensor.From x: %v", err)
	}
	tW, err := tensor.From[float32](wVals, 3, 2)
	if err != nil {
		t.Fatalf("tensor.From w: %v", err)
	}

	plan, err := NewExecutionPlan(g, nil, 1)
	if err != nil {
		t.Fatalf("NewExecutionPlan: %v", err)
	}
	exec := newReferenceExecutor()
	engine := NewExecutionEngine(plan, exec)
	engine.SetInputValue(x.ID, tX)
	engine.SetInputValue(w.ID, tW)
	if err := engine.Run(context.Background(), nil); err != nil {
		t.Fatalf("engine.Run: %v", err)
	}

	compiled, ok := exec.Output(out.ID)
	if !ok {
		t.Fatal("compiled output tensor not found")
	}
	expected := eagerRelu(eagerMatMul(xVals, wVals, 2, 3, 2))
	tExpected, err := tensor.From[float32](expected, 2, 2)
	if err != nil {
		t.Fatalf("tensor.From expected: %v", err)
	}
	if !compareTensors(t, compiled, tExpected, "capture-matmul-relu") {
		t.Fatal("captured graph output differs from eager reference")
	}
	closeAll(t, tX, tW, tExpected, compiled)
}

func TestCaptureRejectsUnsupportedOp(t *testing.T) {
	_, err := Capture("unsupported", func(t *Tracer) {
		a := t.Input(dtype.Float32, []int64{2})
		t.Output(t.Apply(OpType("not_registered_op_xyz"), a))
	})
	if !errors.Is(err, errs.ErrUnsupportedOperation) {
		t.Fatalf("error = %v, want ErrUnsupportedOperation", err)
	}
}

func TestCaptureRejectsForeignValue(t *testing.T) {
	other := NewGraph("other")
	foreign, err := other.AddValue(dtype.Float32, []int64{2})
	if err != nil {
		t.Fatalf("other.AddValue: %v", err)
	}
	_, err = Capture("foreign", func(t *Tracer) {
		t.Output(t.Add(foreign, foreign))
	})
	if !errors.Is(err, errs.ErrValueNotFound) {
		t.Fatalf("error = %v, want ErrValueNotFound", err)
	}
}

func TestCaptureRequiresOutput(t *testing.T) {
	_, err := Capture("no-output", func(t *Tracer) {
		_ = t.Input(dtype.Float32, []int64{2})
	})
	if !errors.Is(err, errs.ErrInvalidArgument) {
		t.Fatalf("error = %v, want ErrInvalidArgument", err)
	}
}

func TestCaptureReportsInferenceError(t *testing.T) {
	_, err := Capture("bad-shape", func(t *Tracer) {
		a := t.Input(dtype.Float32, []int64{2, 2})
		b := t.Input(dtype.Float32, []int64{3, 3})
		t.Output(t.Add(a, b))
	})
	if !errors.Is(err, errs.ErrInvalidArgument) {
		t.Fatalf("error = %v, want ErrInvalidArgument", err)
	}
}

func TestCaptureRejectsNilFunction(t *testing.T) {
	if _, err := Capture("nil", nil); !errors.Is(err, errs.ErrInvalidArgument) {
		t.Fatalf("error = %v, want ErrInvalidArgument", err)
	}
}

func TestCaptureRejectsNilInput(t *testing.T) {
	_, err := Capture("nil-input", func(t *Tracer) {
		t.Output(t.Add(nil, nil))
	})
	if !errors.Is(err, errs.ErrInvalidArgument) {
		t.Fatalf("error = %v, want ErrInvalidArgument", err)
	}
}

func TestCaptureRejectsArityMismatch(t *testing.T) {
	_, err := Capture("arity", func(t *Tracer) {
		a := t.Input(dtype.Float32, []int64{2})
		t.Output(t.Apply(OpAdd, a))
	})
	if !errors.Is(err, errs.ErrInvalidArgument) {
		t.Fatalf("error = %v, want ErrInvalidArgument", err)
	}
}

func TestTracerRejectsUseAfterCapture(t *testing.T) {
	var tracer *Tracer
	_, err := Capture("after", func(t *Tracer) {
		tracer = t
		t.Output(t.Input(dtype.Float32, []int64{1}))
	})
	if err != nil {
		t.Fatalf("Capture: %v", err)
	}
	if value := tracer.Input(dtype.Float32, []int64{1}); value != nil {
		t.Fatalf("Input after Capture = %v, want nil", value)
	}
}
