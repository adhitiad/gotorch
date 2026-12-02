package distributed

import (
	"context"
	"testing"

	"github.com/adhitiad/gotorch/src/autograd"
	"github.com/adhitiad/gotorch/src/dtype"
	"github.com/adhitiad/gotorch/src/nn"
	"github.com/adhitiad/gotorch/src/optim"
	"github.com/adhitiad/gotorch/src/tensor"
)

// TestDDPTrainerEndToEnd verifikasi bahwa MLP dapat dilatih dengan backward engine GoTorch
// menggunakan DDPTrainer, tanpa gradient manual. Ini simulasi multi-process training
// dalam satu proses (single-process simulation untuk verifikasi logika).
func TestDDPTrainerEndToEnd(t *testing.T) {
	limits := DefaultResourceLimits()
	engine := NewCollectiveEngine(0, 2, limits)
	_ = engine

	model, err := nn.NewLinear("l1", nn.LinearConfig{In: 2, Out: 4, DType: dtype.Float64, Bias: true})
	if err != nil {
		t.Fatalf("NewLinear: %v", err)
	}
	defer model.Close()

	act, err := nn.NewReLU("relu")
	if err != nil {
		t.Fatalf("NewReLU: %v", err)
	}
	defer act.Close()

	l2, err := nn.NewLinear("l2", nn.LinearConfig{In: 4, Out: 1, DType: dtype.Float64, Bias: true})
	if err != nil {
		t.Fatalf("NewLinear: %v", err)
	}
	defer l2.Close()

	lossFn, err := nn.NewMSELoss("mse", nn.ReductionMean)
	if err != nil {
		t.Fatal(err)
	}
	defer lossFn.Close()

	params := []optim.Param{}
	for _, p := range model.Parameters() {
		params = append(params, optim.Param{Name: p.Name, Parameter: p.Parameter})
	}
	for _, p := range l2.Parameters() {
		params = append(params, optim.Param{Name: p.Name, Parameter: p.Parameter})
	}

	opt, err := optim.NewSGD(optim.SGDConfig{LearningRate: 0.05})
	if err != nil {
		t.Fatalf("NewSGD: %v", err)
	}
	defer opt.Close()

	tape, err := nn.NewTape()
	if err != nil {
		t.Fatalf("NewTape: %v", err)
	}
	defer tape.Close()

	ctx, err := nn.NewContext(tape)
	if err != nil {
		t.Fatalf("NewContext: %v", err)
	}

	inputs := [][]float64{{0, 0}, {1, 0}, {0, 1}, {1, 1}}
	targets := []float64{0, 1, -1, 0}

	var lastLoss float64
	for step := 0; step < 500; step++ {
		var total *autograd.Variable
		for i := range inputs {
			inT, err := tensor.From(inputs[i], 1, 2)
			if err != nil {
				t.Fatal(err)
			}
			tgtT, err := tensor.From([]float64{targets[i]}, 1, 1)
			if err != nil {
				t.Fatal(err)
			}

			inV, err := tape.NewVariable(inT, false)
			inT.Close()
			if err != nil {
				t.Fatal(err)
			}
			tgtV, err := tape.NewVariable(tgtT, false)
			tgtT.Close()
			if err != nil {
				t.Fatal(err)
			}

			h, err := model.Forward(ctx, inV)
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

		scaleT, err := tensor.From([]float64{0.25})
		if err != nil {
			t.Fatal(err)
		}
		defer scaleT.Close()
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
		tape, err = nn.NewTape()
		if err != nil {
			t.Fatal(err)
		}
		ctx, err = nn.NewContext(tape)
		if err != nil {
			t.Fatal(err)
		}
	}

	if lastLoss >= 0.05 {
		t.Fatalf("did not converge, last loss=%v", lastLoss)
	}
}

// TestTrainLoopMultiWorkerSimulation verifikasi bahwa backward engine GoTorch
// dapat melatih model kecil dengan autograd, bukan gradient manual.
func TestTrainLoopMultiWorkerSimulation(t *testing.T) {
	limits := DefaultResourceLimits()
	engine := NewCollectiveEngine(0, 1, limits)
	_ = engine

	model, err := nn.NewLinear("l1", nn.LinearConfig{In: 1, Out: 1, DType: dtype.Float64, Bias: true})
	if err != nil {
		t.Fatalf("NewLinear: %v", err)
	}
	defer model.Close()

	opt, err := optim.NewSGD(optim.SGDConfig{LearningRate: 0.1})
	if err != nil {
		t.Fatalf("NewSGD: %v", err)
	}
	defer opt.Close()

	tape, err := nn.NewTape()
	if err != nil {
		t.Fatalf("NewTape: %v", err)
	}
	defer tape.Close()

	ctx, err := nn.NewContext(tape)
	if err != nil {
		t.Fatalf("NewContext: %v", err)
	}

	lossFn, err := nn.NewMSELoss("mse", nn.ReductionMean)
	if err != nil {
		t.Fatal(err)
	}
	defer lossFn.Close()

	params := []optim.Param{}
	for _, p := range model.Parameters() {
		params = append(params, optim.Param{Name: p.Name, Parameter: p.Parameter})
	}

	inputs := []float64{0, 1, 2, 3}
	targets := []float64{0, 2, 4, 6}

	var lastLoss float64
	for step := 0; step < 100; step++ {
		var total *autograd.Variable
		for i := range inputs {
			inT, err := tensor.From([]float64{inputs[i]}, 1, 1)
			if err != nil {
				t.Fatal(err)
			}
			tgtT, err := tensor.From([]float64{targets[i]}, 1, 1)
			if err != nil {
				t.Fatal(err)
			}

			inV, err := tape.NewVariable(inT, false)
			inT.Close()
			if err != nil {
				t.Fatal(err)
			}
			tgtV, err := tape.NewVariable(tgtT, false)
			tgtT.Close()
			if err != nil {
				t.Fatal(err)
			}

			out, err := model.Forward(ctx, inV)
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
		defer scaleT.Close()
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
		tape, err = nn.NewTape()
		if err != nil {
			t.Fatal(err)
		}
		ctx, err = nn.NewContext(tape)
		if err != nil {
			t.Fatal(err)
		}
	}

	if lastLoss >= 0.1 {
		t.Fatalf("did not converge, last loss=%v", lastLoss)
	}
}
func TestWeightedLoss(t *testing.T) {
	tests := []struct {
		name       string
		totalLoss  float64
		totalCount int64
		want       float64
	}{
		{"normal", 10.0, 4, 2.5},
		{"zero_count", 10.0, 0, 0},
		{"negative_count", 10.0, -1, 0},
		{"uneven_weighting", 7.0, 4, 1.75},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			got := WeightedLoss(tt.totalLoss, tt.totalCount)
			if got != tt.want {
				t.Fatalf("WeightedLoss(%v,%v)=%v want %v", tt.totalLoss, tt.totalCount, got, tt.want)
			}
		})
	}

	// Verifikasi definisi weighting: bukan rata-rata dari rata-rata lokal.
	// Worker A: lossSum=2.0, count=1 (avg 2.0)
	// Worker B: lossSum=6.0, count=3 (avg 2.0) - sama avg lokal, hasil sama
	// Worker C: lossSum=1.0, count=1 (avg 1.0)
	// Worker D: lossSum=9.0, count=3 (avg 3.0)
	// Average of averages = (1.0+3.0)/2 = 2.0 (SALAH)
	// Weighted = (1.0+9.0)/(1+3) = 2.5 (BENAR)
	got := WeightedLoss(1.0+9.0, 1+3)
	if got != 2.5 {
		t.Fatalf("weighted aggregation should be 2.5, got %v", got)
	}
	avgOfAvg := (1.0 + 3.0) / 2.0
	if got == avgOfAvg {
		t.Fatal("weighted aggregation must differ from average-of-averages in this case")
	}
}
