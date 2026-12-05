package nn

import (
	"context"
	"errors"
	"testing"

	"github.com/adhitiad/gotorch/src/autograd"
	"github.com/adhitiad/gotorch/src/dtype"
	"github.com/adhitiad/gotorch/src/errs"
)

func TestGenericShapeWrappersConcatStackSplit(t *testing.T) {
	t.Run("concat", func(t *testing.T) {
		tape, ctx := newTestContext(t)
		defer tape.Close()
		x := variableOf(t, tape, newTestTensor(t, dtype.Float64, []int64{2, 2}, []float64{1, 2, 3, 4}), true)
		y := variableOf(t, tape, newTestTensor(t, dtype.Float64, []int64{2, 2}, []float64{5, 6, 7, 8}), true)
		joined, err := Concat(ctx, []*autograd.Variable{x, y}, 1)
		if err != nil {
			t.Fatal(err)
		}
		value := mustValue(t, joined)
		defer value.Close()
		assertClose(t, "concat", tensorValues(t, value), []float64{1, 2, 5, 6, 3, 4, 7, 8}, 1e-12)
		sum := mustSum(t, tape, joined)
		if err := tape.Backward(context.Background(), sum); err != nil {
			t.Fatal(err)
		}
		for name, variable := range map[string]*autograd.Variable{"x": x, "y": y} {
			gradient, err := variable.Grad()
			if err != nil {
				t.Fatal(err)
			}
			assertClose(t, name, tensorValues(t, gradient), []float64{1, 1, 1, 1}, 1e-12)
			_ = gradient.Close()
		}
	})

	t.Run("stack", func(t *testing.T) {
		tape, ctx := newTestContext(t)
		defer tape.Close()
		x := variableOf(t, tape, newTestTensor(t, dtype.Float64, []int64{2}, []float64{1, 2}), true)
		y := variableOf(t, tape, newTestTensor(t, dtype.Float64, []int64{2}, []float64{3, 4}), true)
		stacked, err := Stack(ctx, []*autograd.Variable{x, y}, 0)
		if err != nil {
			t.Fatal(err)
		}
		value := mustValue(t, stacked)
		defer value.Close()
		assertClose(t, "stack", tensorValues(t, value), []float64{1, 2, 3, 4}, 1e-12)
		sum := mustSum(t, tape, stacked)
		if err := tape.Backward(context.Background(), sum); err != nil {
			t.Fatal(err)
		}
		for name, variable := range map[string]*autograd.Variable{"x": x, "y": y} {
			gradient, err := variable.Grad()
			if err != nil {
				t.Fatal(err)
			}
			assertClose(t, name, tensorValues(t, gradient), []float64{1, 1}, 1e-12)
			_ = gradient.Close()
		}
	})

	t.Run("split", func(t *testing.T) {
		tape, ctx := newTestContext(t)
		defer tape.Close()
		x := variableOf(t, tape, newTestTensor(t, dtype.Float64, []int64{2, 2}, []float64{1, 2, 3, 4}), true)
		parts, err := Split(ctx, x, 0, []int64{1, 1})
		if err != nil {
			t.Fatal(err)
		}
		if len(parts) != 2 {
			t.Fatalf("split returned %d parts, want 2", len(parts))
		}
		first := mustSum(t, tape, parts[0])
		second := mustSum(t, tape, parts[1])
		total, err := tape.Add(first, second)
		if err != nil {
			t.Fatal(err)
		}
		if err := tape.Backward(context.Background(), total); err != nil {
			t.Fatal(err)
		}
		gradient, err := x.Grad()
		if err != nil {
			t.Fatal(err)
		}
		defer gradient.Close()
		assertClose(t, "split", tensorValues(t, gradient), []float64{1, 1, 1, 1}, 1e-12)
	})
}

func TestGenericShapeWrappersWhereGatherScatter(t *testing.T) {
	t.Run("where", func(t *testing.T) {
		tape, ctx := newTestContext(t)
		defer tape.Close()
		cond := variableOf(t, tape, newTestTensor(t, dtype.Float64, []int64{2, 2}, []float64{1, 0, 1, 0}), false)
		x := variableOf(t, tape, newTestTensor(t, dtype.Float64, []int64{2, 2}, []float64{1, 2, 3, 4}), true)
		y := variableOf(t, tape, newTestTensor(t, dtype.Float64, []int64{2, 2}, []float64{5, 6, 7, 8}), true)
		selected, err := Where(ctx, cond, x, y)
		if err != nil {
			t.Fatal(err)
		}
		value := mustValue(t, selected)
		defer value.Close()
		assertClose(t, "where", tensorValues(t, value), []float64{1, 6, 3, 8}, 1e-12)
		sum := mustSum(t, tape, selected)
		if err := tape.Backward(context.Background(), sum); err != nil {
			t.Fatal(err)
		}
		checkGradient := func(name string, variable *autograd.Variable, want []float64) {
			gradient, err := variable.Grad()
			if err != nil {
				t.Fatal(err)
			}
			defer gradient.Close()
			assertClose(t, name, tensorValues(t, gradient), want, 1e-12)
		}
		checkGradient("x", x, []float64{1, 0, 1, 0})
		checkGradient("y", y, []float64{0, 1, 0, 1})
	})

	t.Run("gather", func(t *testing.T) {
		tape, ctx := newTestContext(t)
		defer tape.Close()
		data := variableOf(t, tape, newTestTensor(t, dtype.Float64, []int64{2, 3}, []float64{1, 2, 3, 4, 5, 6}), true)
		index := variableOf(t, tape, newIntTensor(t, []int64{2, 2}, []int64{0, 2, 2, 0}), false)
		gathered, err := Gather(ctx, data, index, 1)
		if err != nil {
			t.Fatal(err)
		}
		value := mustValue(t, gathered)
		defer value.Close()
		assertClose(t, "gather", tensorValues(t, value), []float64{1, 3, 6, 4}, 1e-12)
		sum := mustSum(t, tape, gathered)
		if err := tape.Backward(context.Background(), sum); err != nil {
			t.Fatal(err)
		}
		gradient, err := data.Grad()
		if err != nil {
			t.Fatal(err)
		}
		defer gradient.Close()
		assertClose(t, "data", tensorValues(t, gradient), []float64{1, 0, 1, 1, 0, 1}, 1e-12)
	})

	t.Run("scatter", func(t *testing.T) {
		tape, ctx := newTestContext(t)
		defer tape.Close()
		data := variableOf(t, tape, newTestTensor(t, dtype.Float64, []int64{2, 3}, []float64{1, 2, 3, 4, 5, 6}), true)
		index := variableOf(t, tape, newIntTensor(t, []int64{2, 1}, []int64{0, 2}), false)
		src := variableOf(t, tape, newTestTensor(t, dtype.Float64, []int64{2, 1}, []float64{10, 20}), true)
		scattered, err := Scatter(ctx, data, index, src, 1)
		if err != nil {
			t.Fatal(err)
		}
		value := mustValue(t, scattered)
		defer value.Close()
		assertClose(t, "scatter", tensorValues(t, value), []float64{10, 2, 3, 4, 5, 20}, 1e-12)
		sum := mustSum(t, tape, scattered)
		if err := tape.Backward(context.Background(), sum); err != nil {
			t.Fatal(err)
		}
		dataGradient, err := data.Grad()
		if err != nil {
			t.Fatal(err)
		}
		defer dataGradient.Close()
		assertClose(t, "data", tensorValues(t, dataGradient), []float64{0, 1, 1, 1, 1, 0}, 1e-12)
		srcGradient, err := src.Grad()
		if err != nil {
			t.Fatal(err)
		}
		defer srcGradient.Close()
		assertClose(t, "src", tensorValues(t, srcGradient), []float64{1, 1}, 1e-12)
	})
}

func TestGenericSolveWrapperGradient(t *testing.T) {
	tape, ctx := newTestContext(t)
	defer tape.Close()
	a := variableOf(t, tape, newTestTensor(t, dtype.Float64, []int64{2, 2}, []float64{2, 0, 0, 4}), true)
	b := variableOf(t, tape, newTestTensor(t, dtype.Float64, []int64{2}, []float64{4, 8}), true)
	solution, err := Solve(ctx, a, b)
	if err != nil {
		t.Fatal(err)
	}
	value := mustValue(t, solution)
	defer value.Close()
	assertClose(t, "solve", tensorValues(t, value), []float64{2, 2}, 1e-12)
	sum := mustSum(t, tape, solution)
	if err := tape.Backward(context.Background(), sum); err != nil {
		t.Fatal(err)
	}
	aGradient, err := a.Grad()
	if err != nil {
		t.Fatal(err)
	}
	defer aGradient.Close()
	assertClose(t, "A", tensorValues(t, aGradient), []float64{-1, -1, -0.5, -0.5}, 1e-12)
	bGradient, err := b.Grad()
	if err != nil {
		t.Fatal(err)
	}
	defer bGradient.Close()
	assertClose(t, "b", tensorValues(t, bGradient), []float64{0.5, 0.25}, 1e-12)
}

func TestGenericWrapperRejectsNilContext(t *testing.T) {
	if _, err := Concat(nil, nil, 0); !errors.Is(err, errs.ErrInvalidArgument) {
		t.Fatalf("Concat(nil) error = %v, want ErrInvalidArgument", err)
	}
	if _, err := Solve(&Context{}, nil, nil); !errors.Is(err, errs.ErrInvalidArgument) {
		t.Fatalf("Solve(empty context) error = %v, want ErrInvalidArgument", err)
	}
}
