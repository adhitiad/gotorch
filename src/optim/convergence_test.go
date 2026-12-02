package optim

import (
	"context"
	"math/rand"
	"testing"

	"github.com/adhitiad/gotorch/src/autograd"
	"github.com/adhitiad/gotorch/src/dtype"
	"github.com/adhitiad/gotorch/src/nn"
	"github.com/adhitiad/gotorch/src/tensor"
)

func TestMLPConvergenceRegression(t *testing.T) {
	// Small MLP: Linear(2,4) -> ReLU -> Linear(4,1), trained on y = x0 - x1.
	// Uses nn + autograd backward + optimizer, no manual gradient.
	rng := rand.New(rand.NewSource(7))
	l1, err := nn.NewLinear("l1", nn.LinearConfig{In: 2, Out: 4, DType: dtype.Float64, Bias: true, RNG: rng})
	if err != nil {
		t.Fatal(err)
	}
	defer l1.Close()
	act, err := nn.NewReLU("relu")
	if err != nil {
		t.Fatal(err)
	}
	defer act.Close()
	l2, err := nn.NewLinear("l2", nn.LinearConfig{In: 4, Out: 1, DType: dtype.Float64, Bias: true, RNG: rng})
	if err != nil {
		t.Fatal(err)
	}
	defer l2.Close()
	lossFn, err := nn.NewMSELoss("mse", nn.ReductionMean)
	if err != nil {
		t.Fatal(err)
	}
	defer lossFn.Close()

	params := []Param{}
	for _, p := range l1.Parameters() {
		params = append(params, Param{Name: p.Name, Parameter: p.Parameter})
	}
	for _, p := range l2.Parameters() {
		params = append(params, Param{Name: p.Name, Parameter: p.Parameter})
	}
	opt, err := NewSGD(SGDConfig{LearningRate: 0.05})
	if err != nil {
		t.Fatal(err)
	}
	defer opt.Close()

	inputs := [][]float64{{0, 0}, {1, 0}, {0, 1}, {1, 1}}
	targets := []float64{0, 1, -1, 0}

	var lastLoss float64
	for step := 0; step < 500; step++ {
		tape, err := nn.NewTape()
		if err != nil {
			t.Fatal(err)
		}
		ctx, err := nn.NewContext(tape)
		if err != nil {
			tape.Close()
			t.Fatal(err)
		}
		var total *autograd.Variable
		for i := range inputs {
			inT, err := tensor.From(inputs[i], 1, 2)
			if err != nil {
				t.Fatal(err)
			}
			tgtT, err := tensor.From([]float64{targets[i]}, 1, 1)
			if err != nil {
				inT.Close()
				t.Fatal(err)
			}
			inV, err := tape.NewVariable(inT, false)
			inT.Close()
			if err != nil {
				tgtT.Close()
				t.Fatal(err)
			}
			tgtV, err := tape.NewVariable(tgtT, false)
			tgtT.Close()
			if err != nil {
				t.Fatal(err)
			}
			h, err := l1.Forward(ctx, inV)
			if err != nil {
				t.Fatal(err)
			}
			h, err = act.Forward(ctx, h)
			if err != nil {
				t.Fatal(err)
			}
			out, err := l2.Forward(ctx, h)
			if err != nil {
				t.Fatal(err)
			}
			loss, err := lossFn.Forward(ctx, out, tgtV)
			if err != nil {
				t.Fatal(err)
			}
			if total == nil {
				total = loss
			} else {
				total, err = tape.Add(total, loss)
				if err != nil {
					t.Fatal(err)
				}
			}
		}
		// mean over 4 samples (rank-0 scalar)
		scaleT, err := tensor.From([]float64{0.25})
		if err != nil {
			t.Fatal(err)
		}
		scaleV, err := tape.NewVariable(scaleT, false)
		scaleT.Close()
		if err != nil {
			t.Fatal(err)
		}
		lossVar, err := tape.Mul(total, scaleV)
		if err != nil {
			t.Fatal(err)
		}
		if err := tape.Backward(context.Background(), lossVar); err != nil {
			t.Fatal(err)
		}
		if err := opt.Step(ctx, params); err != nil {
			t.Fatal(err)
		}
		lv, err := lossVar.Value()
		if err != nil {
			t.Fatal(err)
		}
		vals, err := tensor.Read[float64](lv)
		lv.Close()
		if err != nil {
			t.Fatal(err)
		}
		lastLoss = vals[0]
		_ = tape.Close()
		if lastLoss < 0.01 {
			break
		}
	}
	if lastLoss >= 0.05 {
		t.Fatalf("did not converge, last loss=%v", lastLoss)
	}
}
