package autograd

import (
	"context"
	"testing"

	"github.com/adhitiad/gotorch/src/tensor"
)

func TestSupportRegistryShapeIndexingJVP(t *testing.T) {
	const tolerance = 1e-12
	newInput := func(t *testing.T, tape *Tape) (*Variable, *tensor.Tensor) {
		t.Helper()
		value, err := tensor.From([]float64{1, 2, 3, 4, 5, 6}, 2, 3)
		if err != nil {
			t.Fatal(err)
		}
		defer value.Close()
		seed, err := tensor.From([]float64{0.1, 0.2, 0.3, 0.4, 0.5, 0.6}, 2, 3)
		if err != nil {
			t.Fatal(err)
		}
		input, err := tape.NewVariable(value, true)
		if err != nil {
			seed.Close()
			t.Fatal(err)
		}
		return input, seed
	}
	check := func(t *testing.T, tangent *tensor.Tensor, want []float64) {
		t.Helper()
		got, err := tensor.Read[float64](tangent)
		if err != nil {
			t.Fatal(err)
		}
		if len(got) != len(want) {
			t.Fatalf("tangent has %d values, want %d: %v", len(got), len(want), got)
		}
		for i := range want {
			if diff := got[i] - want[i]; diff > tolerance || diff < -tolerance {
				t.Fatalf("tangent[%d] = %g, want %g (all: %v)", i, got[i], want[i], got)
			}
		}
	}
	run := func(t *testing.T, target *Variable, input *Variable, seed *tensor.Tensor) *tensor.Tensor {
		t.Helper()
		tangent, err := target.tape.JVP(context.Background(), target, map[*Variable]*tensor.Tensor{input: seed})
		if err != nil {
			t.Fatal(err)
		}
		return tangent
	}

	t.Run("concat", func(t *testing.T) {
		tape := NewTape()
		defer tape.Close()
		input, seed := newInput(t, tape)
		defer seed.Close()
		otherValue, err := tensor.From([]float64{7, 8, 9, 10, 11, 12}, 2, 3)
		if err != nil {
			t.Fatal(err)
		}
		defer otherValue.Close()
		other, err := tape.NewVariable(otherValue, false)
		if err != nil {
			t.Fatal(err)
		}
		target, err := tape.Concat([]*Variable{input, other}, 0)
		if err != nil {
			t.Fatal(err)
		}
		tangent := run(t, target, input, seed)
		defer tangent.Close()
		check(t, tangent, []float64{0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0, 0, 0, 0, 0, 0})
	})

	t.Run("stack", func(t *testing.T) {
		tape := NewTape()
		defer tape.Close()
		input, seed := newInput(t, tape)
		defer seed.Close()
		otherValue, err := tensor.From([]float64{7, 8, 9, 10, 11, 12}, 2, 3)
		if err != nil {
			t.Fatal(err)
		}
		defer otherValue.Close()
		other, err := tape.NewVariable(otherValue, false)
		if err != nil {
			t.Fatal(err)
		}
		target, err := tape.Stack([]*Variable{input, other}, 0)
		if err != nil {
			t.Fatal(err)
		}
		tangent := run(t, target, input, seed)
		defer tangent.Close()
		check(t, tangent, []float64{0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0, 0, 0, 0, 0, 0})
	})

	t.Run("split", func(t *testing.T) {
		tape := NewTape()
		defer tape.Close()
		input, seed := newInput(t, tape)
		defer seed.Close()
		parts, err := tape.Split(input, 0, []int64{1, 1})
		if err != nil {
			t.Fatal(err)
		}
		tangent := run(t, parts[0], input, seed)
		defer tangent.Close()
		check(t, tangent, []float64{0.1, 0.2, 0.3})
	})

	t.Run("where", func(t *testing.T) {
		tape := NewTape()
		defer tape.Close()
		input, seed := newInput(t, tape)
		defer seed.Close()
		condValue, err := tensor.From([]float64{1, 0, 1, 0, 1, 0}, 2, 3)
		if err != nil {
			t.Fatal(err)
		}
		defer condValue.Close()
		cond, err := tape.NewVariable(condValue, false)
		if err != nil {
			t.Fatal(err)
		}
		otherValue, err := tensor.From([]float64{7, 8, 9, 10, 11, 12}, 2, 3)
		if err != nil {
			t.Fatal(err)
		}
		defer otherValue.Close()
		other, err := tape.NewVariable(otherValue, false)
		if err != nil {
			t.Fatal(err)
		}
		target, err := tape.Where(cond, input, other)
		if err != nil {
			t.Fatal(err)
		}
		tangent := run(t, target, input, seed)
		defer tangent.Close()
		check(t, tangent, []float64{0.1, 0, 0.3, 0, 0.5, 0})
	})

	t.Run("where_condition_only", func(t *testing.T) {
		tape := NewTape()
		defer tape.Close()
		condValue, err := tensor.From([]float64{1, 0, 1, 0, 1, 0}, 2, 3)
		if err != nil {
			t.Fatal(err)
		}
		defer condValue.Close()
		cond, err := tape.NewVariable(condValue, true)
		if err != nil {
			t.Fatal(err)
		}
		seed, err := tensor.From([]float64{0.1, 0.2, 0.3, 0.4, 0.5, 0.6}, 2, 3)
		if err != nil {
			t.Fatal(err)
		}
		defer seed.Close()
		xValue, err := tensor.From([]float64{1, 2, 3, 4, 5, 6}, 2, 3)
		if err != nil {
			t.Fatal(err)
		}
		defer xValue.Close()
		x, err := tape.NewVariable(xValue, false)
		if err != nil {
			t.Fatal(err)
		}
		yValue, err := tensor.From([]float64{7, 8, 9, 10, 11, 12}, 2, 3)
		if err != nil {
			t.Fatal(err)
		}
		defer yValue.Close()
		y, err := tape.NewVariable(yValue, false)
		if err != nil {
			t.Fatal(err)
		}
		target, err := tape.Where(cond, x, y)
		if err != nil {
			t.Fatal(err)
		}
		tangent := run(t, target, cond, seed)
		defer tangent.Close()
		check(t, tangent, []float64{0, 0, 0, 0, 0, 0})
	})

	t.Run("gather", func(t *testing.T) {
		tape := NewTape()
		defer tape.Close()
		input, seed := newInput(t, tape)
		defer seed.Close()
		indexValue, err := tensor.From([]int64{0, 2, 1, 0}, 2, 2)
		if err != nil {
			t.Fatal(err)
		}
		defer indexValue.Close()
		index, err := tape.NewVariable(indexValue, false)
		if err != nil {
			t.Fatal(err)
		}
		target, err := tape.Gather(input, index, 1)
		if err != nil {
			t.Fatal(err)
		}
		tangent := run(t, target, input, seed)
		defer tangent.Close()
		check(t, tangent, []float64{0.1, 0.3, 0.5, 0.4})
	})

	t.Run("scatter", func(t *testing.T) {
		tape := NewTape()
		defer tape.Close()
		input, seed := newInput(t, tape)
		defer seed.Close()
		indexValue, err := tensor.From([]int64{0, 2}, 2, 1)
		if err != nil {
			t.Fatal(err)
		}
		defer indexValue.Close()
		index, err := tape.NewVariable(indexValue, false)
		if err != nil {
			t.Fatal(err)
		}
		srcValue, err := tensor.From([]float64{10, 20}, 2, 1)
		if err != nil {
			t.Fatal(err)
		}
		defer srcValue.Close()
		src, err := tape.NewVariable(srcValue, false)
		if err != nil {
			t.Fatal(err)
		}
		target, err := tape.Scatter(input, index, src, 1)
		if err != nil {
			t.Fatal(err)
		}
		tangent := run(t, target, input, seed)
		defer tangent.Close()
		check(t, tangent, []float64{0, 0.2, 0.3, 0.4, 0.5, 0})
	})
}
