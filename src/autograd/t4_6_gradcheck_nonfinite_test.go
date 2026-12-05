package autograd

import (
	"context"
	"errors"
	"math"
	"strings"
	"testing"

	"github.com/adhitiad/gotorch/src/errs"
	"github.com/adhitiad/gotorch/src/tensor"
)

func TestCheckGradientRejectsNonFiniteEvaluation(t *testing.T) {
	run := func(t *testing.T, input *tensor.Tensor, fn ScalarFunction) error {
		t.Helper()
		defer input.Close()
		result, err := CheckGradient(context.Background(), input, fn, GradientCheckOptions{})
		if result.Passed {
			t.Fatal("non-finite evaluation must not report Passed=true")
		}
		return err
	}

	t.Run("base_nan", func(t *testing.T) {
		input, err := tensor.From([]float64{1, -1}, 2)
		if err != nil {
			t.Fatal(err)
		}
		err = run(t, input, func(_ context.Context, tape *Tape, v *Variable) (*Variable, error) {
			logged, err := tape.Log(v)
			if err != nil {
				return nil, err
			}
			return tape.Sum(logged)
		})
		if !errors.Is(err, errs.ErrInvalidArgument) || !strings.Contains(err.Error(), "non-finite") {
			t.Fatalf("base NaN error = %v, want ErrInvalidArgument with non-finite context", err)
		}
	})

	t.Run("base_inf", func(t *testing.T) {
		input, err := tensor.From([]float64{0}, 1)
		if err != nil {
			t.Fatal(err)
		}
		err = run(t, input, func(_ context.Context, tape *Tape, v *Variable) (*Variable, error) {
			one, err := tensor.From([]float64{1}, 1)
			if err != nil {
				return nil, err
			}
			defer one.Close()
			oneVariable, err := tape.NewVariable(one, false)
			if err != nil {
				return nil, err
			}
			divided, err := tape.Div(oneVariable, v)
			if err != nil {
				return nil, err
			}
			return tape.Sum(divided)
		})
		if !errors.Is(err, errs.ErrInvalidArgument) || !strings.Contains(err.Error(), "non-finite") {
			t.Fatalf("base Inf error = %v, want ErrInvalidArgument with non-finite context", err)
		}
	})

	t.Run("stencil_crosses_log_domain", func(t *testing.T) {
		input, err := tensor.From([]float64{1e-7}, 1)
		if err != nil {
			t.Fatal(err)
		}
		err = run(t, input, func(_ context.Context, tape *Tape, v *Variable) (*Variable, error) {
			logged, err := tape.Log(v)
			if err != nil {
				return nil, err
			}
			return tape.Sum(logged)
		})
		if !errors.Is(err, errs.ErrInvalidArgument) || !strings.Contains(err.Error(), "element 0") {
			t.Fatalf("stencil error = %v, want ErrInvalidArgument naming element 0", err)
		}
	})

	t.Run("stencil_crosses_sqrt_domain", func(t *testing.T) {
		input, err := tensor.From([]float64{0}, 1)
		if err != nil {
			t.Fatal(err)
		}
		err = run(t, input, func(_ context.Context, tape *Tape, v *Variable) (*Variable, error) {
			rooted, err := tape.Sqrt(v)
			if err != nil {
				return nil, err
			}
			return tape.Sum(rooted)
		})
		if !errors.Is(err, errs.ErrInvalidArgument) || !strings.Contains(err.Error(), "element 0") {
			t.Fatalf("stencil error = %v, want ErrInvalidArgument naming element 0", err)
		}
	})
}

// TestNonFiniteDomainGradientsT46 pins the IEEE-754 analytic semantics at
// singular points. Finite differences are deliberately not used here: the
// primal or its step stencil is non-finite, so only the formal derivative
// formula is meaningful.
func TestNonFiniteDomainGradientsT46(t *testing.T) {
	ctx := context.Background()

	t.Run("div_vjp", func(t *testing.T) {
		tape := NewTape()
		defer tape.Close()
		xv, err := tensor.From([]float64{2}, 1)
		if err != nil {
			t.Fatal(err)
		}
		defer xv.Close()
		yv, err := tensor.From([]float64{0}, 1)
		if err != nil {
			t.Fatal(err)
		}
		defer yv.Close()
		x, err := tape.NewVariable(xv, true)
		if err != nil {
			t.Fatal(err)
		}
		y, err := tape.NewVariable(yv, true)
		if err != nil {
			t.Fatal(err)
		}
		divided, err := tape.Div(x, y)
		if err != nil {
			t.Fatal(err)
		}
		loss, err := tape.Sum(divided)
		if err != nil {
			t.Fatal(err)
		}
		if err := tape.Backward(ctx, loss); err != nil {
			t.Fatal(err)
		}
		gx, err := x.Grad()
		if err != nil {
			t.Fatal(err)
		}
		defer gx.Close()
		gy, err := y.Grad()
		if err != nil {
			t.Fatal(err)
		}
		defer gy.Close()
		gxv, err := tensor.Read[float64](gx)
		if err != nil {
			t.Fatal(err)
		}
		gyv, err := tensor.Read[float64](gy)
		if err != nil {
			t.Fatal(err)
		}
		if len(gxv) != 1 || !math.IsInf(gxv[0], 1) {
			t.Fatalf("dx = %v, want +Inf", gxv)
		}
		if len(gyv) != 1 || !math.IsInf(gyv[0], -1) {
			t.Fatalf("dy = %v, want -Inf", gyv)
		}
	})

	t.Run("div_jvp", func(t *testing.T) {
		build := func(t *testing.T) (*Tape, *Variable, *Variable, *Variable) {
			t.Helper()
			tape := NewTape()
			xv, err := tensor.From([]float64{2}, 1)
			if err != nil {
				t.Fatal(err)
			}
			yv, err := tensor.From([]float64{0}, 1)
			if err != nil {
				t.Fatal(err)
			}
			x, err := tape.NewVariable(xv, true)
			if err != nil {
				t.Fatal(err)
			}
			y, err := tape.NewVariable(yv, true)
			if err != nil {
				t.Fatal(err)
			}
			_ = xv.Close()
			_ = yv.Close()
			divided, err := tape.Div(x, y)
			if err != nil {
				t.Fatal(err)
			}
			return tape, x, y, divided
		}

		tape, x, _, divided := build(t)
		defer tape.Close()
		seedX, err := tensor.From([]float64{1}, 1)
		if err != nil {
			t.Fatal(err)
		}
		defer seedX.Close()
		tangentX, err := tape.JVP(ctx, divided, map[*Variable]*tensor.Tensor{x: seedX})
		if err != nil {
			t.Fatal(err)
		}
		defer tangentX.Close()
		valuesX, err := tensor.Read[float64](tangentX)
		if err != nil {
			t.Fatal(err)
		}
		if len(valuesX) != 1 || !math.IsInf(valuesX[0], 1) {
			t.Fatalf("dx tangent = %v, want +Inf", valuesX)
		}

		tapeY, _, y, dividedY := build(t)
		defer tapeY.Close()
		seedY, err := tensor.From([]float64{1}, 1)
		if err != nil {
			t.Fatal(err)
		}
		defer seedY.Close()
		tangentY, err := tapeY.JVP(ctx, dividedY, map[*Variable]*tensor.Tensor{y: seedY})
		if err != nil {
			t.Fatal(err)
		}
		defer tangentY.Close()
		valuesY, err := tensor.Read[float64](tangentY)
		if err != nil {
			t.Fatal(err)
		}
		if len(valuesY) != 1 || !math.IsInf(valuesY[0], -1) {
			t.Fatalf("dy tangent = %v, want -Inf", valuesY)
		}
	})

	t.Run("log_vjp", func(t *testing.T) {
		tape := NewTape()
		defer tape.Close()
		xv, err := tensor.From([]float64{0, -1}, 2)
		if err != nil {
			t.Fatal(err)
		}
		defer xv.Close()
		x, err := tape.NewVariable(xv, true)
		if err != nil {
			t.Fatal(err)
		}
		logged, err := tape.Log(x)
		if err != nil {
			t.Fatal(err)
		}
		loss, err := tape.Sum(logged)
		if err != nil {
			t.Fatal(err)
		}
		if err := tape.Backward(ctx, loss); err != nil {
			t.Fatal(err)
		}
		gradient, err := x.Grad()
		if err != nil {
			t.Fatal(err)
		}
		defer gradient.Close()
		values, err := tensor.Read[float64](gradient)
		if err != nil {
			t.Fatal(err)
		}
		if len(values) != 2 || !math.IsInf(values[0], 1) || values[1] != -1 {
			t.Fatalf("dlog = %v, want [+Inf, -1]", values)
		}
	})

	t.Run("log_jvp_at_zero", func(t *testing.T) {
		tape := NewTape()
		defer tape.Close()
		xv, err := tensor.From([]float64{0}, 1)
		if err != nil {
			t.Fatal(err)
		}
		defer xv.Close()
		x, err := tape.NewVariable(xv, true)
		if err != nil {
			t.Fatal(err)
		}
		logged, err := tape.Log(x)
		if err != nil {
			t.Fatal(err)
		}
		seed, err := tensor.From([]float64{1}, 1)
		if err != nil {
			t.Fatal(err)
		}
		defer seed.Close()
		tangent, err := tape.JVP(ctx, logged, map[*Variable]*tensor.Tensor{x: seed})
		if err != nil {
			t.Fatal(err)
		}
		defer tangent.Close()
		values, err := tensor.Read[float64](tangent)
		if err != nil {
			t.Fatal(err)
		}
		if len(values) != 1 || !math.IsInf(values[0], 1) {
			t.Fatalf("log tangent = %v, want +Inf", values)
		}
	})

	t.Run("sqrt_vjp", func(t *testing.T) {
		tape := NewTape()
		defer tape.Close()
		xv, err := tensor.From([]float64{0, -1}, 2)
		if err != nil {
			t.Fatal(err)
		}
		defer xv.Close()
		x, err := tape.NewVariable(xv, true)
		if err != nil {
			t.Fatal(err)
		}
		rooted, err := tape.Sqrt(x)
		if err != nil {
			t.Fatal(err)
		}
		loss, err := tape.Sum(rooted)
		if err != nil {
			t.Fatal(err)
		}
		if err := tape.Backward(ctx, loss); err != nil {
			t.Fatal(err)
		}
		gradient, err := x.Grad()
		if err != nil {
			t.Fatal(err)
		}
		defer gradient.Close()
		values, err := tensor.Read[float64](gradient)
		if err != nil {
			t.Fatal(err)
		}
		if len(values) != 2 || !math.IsInf(values[0], 1) || !math.IsNaN(values[1]) {
			t.Fatalf("dsqrt = %v, want [+Inf, NaN]", values)
		}
	})
}
