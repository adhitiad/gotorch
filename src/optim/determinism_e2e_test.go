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

func TestDeterministicE2ETrainingRegression(t *testing.T) {
	// E2E deterministik kecil: Linear(2,1)+bias, MSE, SGD fixed seed.
	// Input/target memodelkan y = x0 + x1. Nilai expected dikunci agar regresi numerik terdeteksi.
	run := func() (float64, []float64, []float64) {
		rng := rand.New(rand.NewSource(42))
		l, err := nn.NewLinear("l", nn.LinearConfig{In: 2, Out: 1, DType: dtype.Float64, Bias: true, RNG: rng})
		if err != nil {
			t.Fatal(err)
		}
		defer l.Close()
		lossFn, err := nn.NewMSELoss("mse", nn.ReductionMean)
		if err != nil {
			t.Fatal(err)
		}
		defer lossFn.Close()

		params := []Param{}
		for _, p := range l.Parameters() {
			params = append(params, Param{Name: p.Name, Parameter: p.Parameter})
		}
		opt, err := NewSGD(SGDConfig{LearningRate: 0.1})
		if err != nil {
			t.Fatal(err)
		}
		defer opt.Close()

		inputs := [][]float64{{0, 0}, {1, 0}, {0, 1}, {1, 1}}
		targets := []float64{0, 1, 1, 2}
		var last float64
		for step := 0; step < 30; step++ {
			tape, err := nn.NewTape()
			if err != nil {
				t.Fatal(err)
			}
			ctx, err := nn.NewContext(tape)
			if err != nil {
				_ = tape.Close()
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
					_ = inT.Close()
					t.Fatal(err)
				}
				inV, err := tape.NewVariable(inT, false)
				_ = inT.Close()
				if err != nil {
					_ = tgtT.Close()
					t.Fatal(err)
				}
				tgtV, err := tape.NewVariable(tgtT, false)
				_ = tgtT.Close()
				if err != nil {
					t.Fatal(err)
				}
				out, err := l.Forward(ctx, inV)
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
			scaleT, err := tensor.From([]float64{0.25})
			if err != nil {
				t.Fatal(err)
			}
			scaleV, err := tape.NewVariable(scaleT, false)
			_ = scaleT.Close()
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
			_ = lv.Close()
			if err != nil {
				t.Fatal(err)
			}
			last = vals[0]
			if err := tape.Close(); err != nil {
				t.Fatal(err)
			}
		}

		readParam := func(name string) []float64 {
			for _, p := range params {
				if p.Name != name {
					continue
				}
				snap, err := p.Parameter.Snapshot()
				if err != nil {
					t.Fatal(err)
				}
				v, err := tensor.Read[float64](snap)
				_ = snap.Close()
				if err != nil {
					t.Fatal(err)
				}
				return v
			}
			t.Fatalf("param %s not found", name)
			return nil
		}
		return last, readParam("l.bias"), readParam("l.weight")
	}

	loss1, bias1, weight1 := run()
	loss2, bias2, weight2 := run()

	// Deterministik: dua run identik harus sama persis (toleransi sangat ketat).
	if math.Abs(loss1-loss2) > 1e-12 {
		t.Fatalf("loss tidak deterministik: %g vs %g", loss1, loss2)
	}
	for i := range bias1 {
		if math.Abs(bias1[i]-bias2[i]) > 1e-12 {
			t.Fatalf("bias tidak deterministik: %v vs %v", bias1, bias2)
		}
	}
	for i := range weight1 {
		if math.Abs(weight1[i]-weight2[i]) > 1e-12 {
			t.Fatalf("weight tidak deterministik: %v vs %v", weight1, weight2)
		}
	}

	wantLoss := 0.11988523641983639
	wantBias := []float64{0.5274002709826578}
	wantWeight := []float64{0.6694869701078366, 0.4412023921104052}

	if math.Abs(loss1-wantLoss) > 1e-10 {
		t.Fatalf("loss=%0.17g want=%0.17g", loss1, wantLoss)
	}
	for i, w := range wantBias {
		if math.Abs(bias1[i]-w) > 1e-10 {
			t.Fatalf("bias[%d]=%0.17g want=%0.17g", i, bias1[i], w)
		}
	}
	for i, w := range wantWeight {
		if math.Abs(weight1[i]-w) > 1e-10 {
			t.Fatalf("weight[%d]=%0.17g want=%0.17g", i, weight1[i], w)
		}
	}
	if loss1 >= 0.2 {
		t.Fatalf("loss tidak cukup turun: %g", loss1)
	}
}
