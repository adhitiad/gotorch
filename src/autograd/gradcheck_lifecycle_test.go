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

func TestCheckGradientDTypeAwareDefaults(t *testing.T) {
	// float32 defaults differ from float64 defaults
	s32, a32, r32, _ := normalizedCheckOptions(dtype.Float32, GradientCheckOptions{})
	s64, a64, r64, _ := normalizedCheckOptions(dtype.Float64, GradientCheckOptions{})
	if s32 == s64 || a32 == a64 || r32 == r64 {
		t.Fatalf("expected dtype-specific defaults, got f32(%g,%g,%g) f64(%g,%g,%g)", s32, a32, r32, s64, a64, r64)
	}
	if s32 <= s64 {
		t.Fatalf("expected float32 step larger than float64: %g %g", s32, s64)
	}
}

func TestBackwardWithGradientExplicitSeed(t *testing.T) {
	input, _ := tensor.From([]float64{1, 2, 3}, 3)
	defer input.Close()
	seed, _ := tensor.From([]float64{2, 2, 2}, 3)
	defer seed.Close()
	tape := NewTape()
	defer tape.Close()
	x, _ := tape.NewVariable(input, true)
	y, err := tape.Mul(x, x) // dy/dx = 2x
	if err != nil {
		t.Fatal(err)
	}
	if err := tape.BackwardWithGradient(context.Background(), y, seed); err != nil {
		t.Fatal(err)
	}
	g, err := x.Grad()
	if err != nil {
		t.Fatal(err)
	}
	defer g.Close()
	got, _ := tensor.Read[float64](g)
	want := []float64{4, 8, 12}
	if !reflect.DeepEqual(got, want) {
		t.Fatalf("got=%v want=%v", got, want)
	}
}

func TestSharedParameterReusedInGraph(t *testing.T) {
	// Same variable used twice in a single expression: y = x*x + x => dy/dx = 2x+1
	input, _ := tensor.From([]float64{2, 3}, 2)
	defer input.Close()
	tape := NewTape()
	defer tape.Close()
	x, _ := tape.NewVariable(input, true)
	sq, _ := tape.Mul(x, x)
	y, err := tape.Add(sq, x)
	if err != nil {
		t.Fatal(err)
	}
	loss, _ := tape.Sum(y)
	if err := tape.Backward(context.Background(), loss); err != nil {
		t.Fatal(err)
	}
	g, _ := x.Grad()
	defer g.Close()
	got, _ := tensor.Read[float64](g)
	want := []float64{5, 7}
	if !reflect.DeepEqual(got, want) {
		t.Fatalf("got=%v want=%v", got, want)
	}
}

func TestNonDifferentiableOperationProducesNoGrad(t *testing.T) {
	// Output of op on non-requires-grad inputs should not accumulate grad
	a, _ := tensor.From([]float64{1, 2}, 2)
	b, _ := tensor.From([]float64{3, 4}, 2)
	defer a.Close()
	defer b.Close()
	tape := NewTape()
	defer tape.Close()
	va, _ := tape.NewVariable(a, false)
	vb, _ := tape.NewVariable(b, false)
	y, err := tape.Add(va, vb)
	if err != nil {
		t.Fatal(err)
	}
	if y.RequiresGrad() {
		t.Fatal("output of non-differentiable op should not require grad")
	}
	if err := tape.Backward(context.Background(), y); !errors.Is(err, errs.ErrNoGradient) {
		t.Fatalf("backward=%v want ErrNoGradient", err)
	}
}

func TestViewNonContiguousBackward(t *testing.T) {
	// Transpose creates a strided/non-contiguous view in tensor; autograd should
	// handle it through value copy/read semantics.
	base, err := tensor.From([]float64{1, 2, 3, 4, 5, 6}, 2, 3)
	if err != nil {
		t.Fatal(err)
	}
	defer base.Close()
	tr, err := base.Transpose(1, 0)
	if err != nil {
		t.Skipf("transpose view not supported: %v", err)
	}
	defer tr.Close()
	meta, err := tr.Metadata()
	if err != nil {
		t.Fatal(err)
	}
	if meta.IsContiguous() {
		t.Skip("transpose returned contiguous; view case not applicable")
	}
	tape := NewTape()
	defer tape.Close()
	x, err := tape.NewVariable(tr, true)
	if err != nil {
		t.Fatal(err)
	}
	y, err := tape.Sum(x)
	if err != nil {
		t.Fatal(err)
	}
	if err := tape.Backward(context.Background(), y); err != nil {
		t.Fatal(err)
	}
	g, err := x.Grad()
	if err != nil {
		t.Fatal(err)
	}
	defer g.Close()
	got, _ := tensor.Read[float64](g)
	for i, v := range got {
		if math.Abs(v-1) > 1e-12 {
			t.Fatalf("grad[%d]=%v", i, v)
		}
	}
	gs, _ := g.Metadata()
	if !reflect.DeepEqual(gs.Shape().Dims(), []int64{3, 2}) {
		t.Fatalf("grad shape=%v", gs.Shape().Dims())
	}
}

func TestCleanupOnBackwardErrorAndCancellation(t *testing.T) {
	// Error path: custom backward returns error, no partial gradient committed.
	input, _ := tensor.From([]float64{1, 2}, 2)
	defer input.Close()
	tape := NewTape()
	defer tape.Close()
	fail := Operation{
		Name: "fail2e",
		Backward: func(context.Context, *tensor.Tensor, []*tensor.Tensor, *tensor.Tensor) ([]*tensor.Tensor, error) {
			return nil, errors.New("boom")
		},
	}
	if err := tape.RegisterOperation(fail); err != nil {
		t.Fatal(err)
	}
	x, _ := tape.NewVariable(input, true)
	outV, _ := tensor.From([]float64{1, 2}, 2)
	defer outV.Close()
	y, err := tape.Apply("fail2e", []*Variable{x}, outV)
	if err != nil {
		t.Fatal(err)
	}
	if err := tape.Backward(context.Background(), y); err == nil {
		t.Fatal("expected error")
	}
	if _, err := x.Grad(); !errors.Is(err, errs.ErrNoGradient) {
		t.Fatalf("grad after error=%v", err)
	}

	// Cancellation path
	tape2 := NewTape()
	defer tape2.Close()
	x2, _ := tape2.NewVariable(input, true)
	y2, _ := tape2.Sum(x2)
	ctx, cancel := context.WithCancel(context.Background())
	cancel()
	if err := tape2.Backward(ctx, y2); !errors.Is(err, context.Canceled) {
		t.Fatalf("cancel=%v", err)
	}
	if _, err := x2.Grad(); !errors.Is(err, errs.ErrNoGradient) {
		t.Fatalf("grad after cancel=%v", err)
	}
}

func TestGradientAccumulationStress(t *testing.T) {
	input, _ := tensor.From([]float64{1, 2, 3, 4}, 4)
	defer input.Close()
	tape := NewTape()
	defer tape.Close()
	x, _ := tape.NewVariable(input, true)
	y, err := tape.Mul(x, x)
	if err != nil {
		t.Fatal(err)
	}
	loss, _ := tape.Sum(y)
	for i := 0; i < 50; i++ {
		if err := tape.Backward(context.Background(), loss); err != nil {
			t.Fatalf("iter %d: %v", i, err)
		}
	}
	g, err := x.Grad()
	if err != nil {
		t.Fatal(err)
	}
	defer g.Close()
	got, _ := tensor.Read[float64](g)
	want := []float64{100, 200, 300, 400} // 50 * 2x
	for i := range want {
		if math.Abs(got[i]-want[i]) > 1e-9 {
			t.Fatalf("got=%v want=%v", got, want)
		}
	}
	if err := tape.ZeroGrad(); err != nil {
		t.Fatal(err)
	}
	if _, err := x.Grad(); !errors.Is(err, errs.ErrNoGradient) {
		t.Fatalf("after ZeroGrad: %v", err)
	}
}

func FuzzAutogradBinaryOps(f *testing.F) {
	f.Add([]byte{1, 2, 3, 4, 5, 6, 7, 8}, byte(0))
	f.Add([]byte{0, 0, 0, 0}, byte(1))
	f.Fuzz(func(t *testing.T, data []byte, opSel byte) {
		if len(data) < 8 {
			return
		}
		// Build two small float64 tensors from bytes; ensure no panic.
		n := len(data) / 8
		if n > 8 {
			n = 8
		}
		vals := make([]float64, n)
		for i := 0; i < n; i++ {
			v := float64(int8(data[i])) / 16.0
			vals[i] = v
		}
		a, err := tensor.From(append([]float64(nil), vals...), int64(n))
		if err != nil {
			return
		}
		defer a.Close()
		b, err := tensor.From(append([]float64(nil), vals...), int64(n))
		if err != nil {
			return
		}
		defer b.Close()
		tape := NewTape()
		defer tape.Close()
		va, err := tape.NewVariable(a, true)
		if err != nil {
			return
		}
		vb, err := tape.NewVariable(b, true)
		if err != nil {
			return
		}
		var y *Variable
		switch opSel % 4 {
		case 0:
			y, err = tape.Add(va, vb)
		case 1:
			y, err = tape.Sub(va, vb)
		case 2:
			y, err = tape.Mul(va, vb)
		default:
			y, err = tape.Div(va, vb)
		}
		if err != nil {
			return
		}
		loss, err := tape.Sum(y)
		if err != nil {
			return
		}
		_ = tape.Backward(context.Background(), loss)
	})
}

func FuzzAutogradGraphLifetime(f *testing.F) {
	f.Add([]byte{1, 2, 3, 4}, uint8(0))
	f.Add([]byte{9, 8, 7, 6, 5, 4, 3, 2}, uint8(1))
	f.Fuzz(func(t *testing.T, data []byte, mode uint8) {
		if len(data) < 4 {
			return
		}
		n := len(data)
		if n > 8 {
			n = 8
		}
		vals := make([]float64, n)
		for i := 0; i < n; i++ {
			vals[i] = float64(int8(data[i]%32)) / 8.0
		}
		in, err := tensor.From(append([]float64(nil), vals...), int64(n))
		if err != nil {
			return
		}
		defer in.Close()
		tape := NewTape()
		x, err := tape.NewVariable(in, true)
		if err != nil {
			tape.Close()
			return
		}
		// Build a small random-ish graph
		y := x
		switch mode % 4 {
		case 0:
			y, err = tape.Mul(x, x)
		case 1:
			y, err = tape.Neg(x)
		case 2:
			y, err = tape.Add(x, x)
		default:
			y, err = tape.Exp(x)
		}
		if err != nil {
			tape.Close()
			return
		}
		loss, err := tape.Sum(y)
		if err != nil {
			tape.Close()
			return
		}
		ctx, cancel := context.WithCancel(context.Background())
		if mode%3 == 0 {
			cancel() // exercise cancellation path
		} else {
			defer cancel()
		}
		_ = tape.Backward(ctx, loss)
		_ = tape.ZeroGrad()
		_ = tape.Close()
		// Post-close access should error, not panic
		_, _ = x.Grad()
	})
}

func FuzzTensorMetadataShapes(f *testing.F) {
	f.Add(int64(2), int64(3), []byte{1, 2, 3, 4, 5, 6})
	f.Add(int64(0), int64(1), []byte{})
	f.Fuzz(func(t *testing.T, d0, d1 int64, raw []byte) {
		// Bounded shape fuzz: avoid huge allocations.
		if d0 < -2 || d0 > 8 || d1 < -2 || d1 > 8 {
			return
		}
		dims := []int64{}
		if d0 != -2 {
			dims = append(dims, d0)
		}
		if d1 != -2 {
			dims = append(dims, d1)
		}
		numel := int64(1)
		for _, d := range dims {
			if d < 0 {
				return
			}
			numel *= d
			if numel > 64 {
				return
			}
		}
		vals := make([]float64, numel)
		for i := int64(0); i < numel; i++ {
			if int(i) < len(raw) {
				vals[i] = float64(raw[i])
			}
		}
		ten, err := tensor.From(vals, dims...)
		if err != nil {
			return
		}
		defer ten.Close()
		tape := NewTape()
		defer tape.Close()
		v, err := tape.NewVariable(ten, true)
		if err != nil {
			return
		}
		// Exercise reshape/sum where valid
		s, err := tape.Sum(v)
		if err != nil {
			return
		}
		_ = tape.Backward(context.Background(), s)
	})
}
