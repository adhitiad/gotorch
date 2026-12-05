package optim

import (
	"context"
	"math"
	"math/rand"
	"testing"

	"github.com/adhitiad/gotorch/src/autograd"
	"github.com/adhitiad/gotorch/src/dtype"
	"github.com/adhitiad/gotorch/src/nn"
	"github.com/adhitiad/gotorch/src/tensor"
)

// runFactorizationWorkflow menjalankan satu siklus forward/backward/step dengan
// layer Linear dan memastikan gradien finite serta bobot berubah.
func runFactorizationWorkflow(t *testing.T, build func(ctx *nn.Context, tape *autograd.Tape, projected *autograd.Variable) (*autograd.Variable, error)) {
	t.Helper()
	layer, err := nn.NewLinear("linear", nn.LinearConfig{
		In:    2,
		Out:   2,
		DType: dtype.Float64,
		RNG:   rand.New(rand.NewSource(11)),
	})
	if err != nil {
		t.Fatal(err)
	}
	defer layer.Close()
	parameters := Parameters(layer)
	before, err := tensor.Read[float64](layer.Weight.Value())
	if err != nil {
		t.Fatal(err)
	}

	tape, err := nn.NewTape()
	if err != nil {
		t.Fatal(err)
	}
	defer tape.Close()
	ctx, err := nn.NewContext(tape)
	if err != nil {
		t.Fatal(err)
	}
	inputTensor, err := tensor.From([]float64{1, 2, 3, 4}, 2, 2)
	if err != nil {
		t.Fatal(err)
	}
	defer inputTensor.Close()
	input, err := tape.NewVariable(inputTensor, false)
	if err != nil {
		t.Fatal(err)
	}
	projected, err := layer.Forward(ctx, input)
	if err != nil {
		t.Fatal(err)
	}
	loss, err := build(ctx, tape, projected)
	if err != nil {
		t.Fatal(err)
	}
	if err := tape.Backward(context.Background(), loss); err != nil {
		t.Fatal(err)
	}
	for _, parameter := range parameters {
		variable, err := ctx.Variable(parameter.Parameter)
		if err != nil {
			t.Fatalf("parameter variable: %v", err)
		}
		gradient, err := variable.Grad()
		if err != nil {
			t.Fatalf("parameter gradient: %v", err)
		}
		values, err := tensor.Read[float64](gradient)
		_ = gradient.Close()
		if err != nil {
			t.Fatal(err)
		}
		for i, v := range values {
			if math.IsNaN(v) || math.IsInf(v, 0) {
				t.Fatalf("parameter gradient[%d] is not finite: %g", i, v)
			}
		}
	}

	optimizer, err := NewSGD(SGDConfig{LearningRate: 0.05})
	if err != nil {
		t.Fatal(err)
	}
	defer optimizer.Close()
	if err := optimizer.Step(ctx, parameters); err != nil {
		t.Fatal(err)
	}
	after, err := tensor.Read[float64](layer.Weight.Value())
	if err != nil {
		t.Fatal(err)
	}
	changed := false
	for i := range before {
		if math.IsNaN(after[i]) || math.IsInf(after[i], 0) {
			t.Fatalf("weight[%d] is not finite after step: %g", i, after[i])
		}
		if before[i] != after[i] {
			changed = true
		}
	}
	if !changed {
		t.Fatal("optimizer step did not update any weight")
	}
}

func TestT46FactorizationOptimizerWorkflow(t *testing.T) {
	t.Run("cholesky", func(t *testing.T) {
		runFactorizationWorkflow(t, func(ctx *nn.Context, tape *autograd.Tape, projected *autograd.Variable) (*autograd.Variable, error) {
			transposed, err := tape.Transpose(projected, 1, 0)
			if err != nil {
				return nil, err
			}
			gram, err := tape.MatMul(transposed, projected)
			if err != nil {
				return nil, err
			}
			identityTensor, err := tensor.From([]float64{1, 0, 0, 1}, 2, 2)
			if err != nil {
				return nil, err
			}
			defer identityTensor.Close()
			identity, err := tape.NewVariable(identityTensor, false)
			if err != nil {
				return nil, err
			}
			regularized, err := tape.Add(gram, identity)
			if err != nil {
				return nil, err
			}
			factor, err := nn.Cholesky(ctx, regularized)
			if err != nil {
				return nil, err
			}
			return tape.Sum(factor)
		})
	})

	t.Run("least_squares", func(t *testing.T) {
		runFactorizationWorkflow(t, func(ctx *nn.Context, tape *autograd.Tape, projected *autograd.Variable) (*autograd.Variable, error) {
			// A full column rank 4x2, b = flatten(projected) sebagai rank-1.
			aTensor, err := tensor.From([]float64{1, 0, 1, 0.5, 1, 1, 1, 1.5}, 4, 2)
			if err != nil {
				return nil, err
			}
			defer aTensor.Close()
			a, err := tape.NewVariable(aTensor, false)
			if err != nil {
				return nil, err
			}
			b, err := nn.Reshape(ctx, projected, 4)
			if err != nil {
				return nil, err
			}
			solution, err := nn.LeastSquares(ctx, a, b)
			if err != nil {
				return nil, err
			}
			return tape.Sum(solution)
		})
	})

	t.Run("qr", func(t *testing.T) {
		runFactorizationWorkflow(t, func(ctx *nn.Context, tape *autograd.Tape, projected *autograd.Variable) (*autograd.Variable, error) {
			_, r, err := nn.QR(ctx, projected)
			if err != nil {
				return nil, err
			}
			return tape.Sum(r)
		})
	})
}
