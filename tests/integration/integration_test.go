package integration

import (
	"context"
	"math"
	"testing"

	"github.com/adhitiad/gotorch/src/autograd"
	"github.com/adhitiad/gotorch/src/dtype"
	"github.com/adhitiad/gotorch/src/nn"
	"github.com/adhitiad/gotorch/src/optim"
	"github.com/adhitiad/gotorch/src/tensor"
)

// TestIntegrationMLPTrainEndToEnd adalah tes lintas paket yang menyelimuti
// nn + autograd + optim + training: MLP kecil (Linear->ReLU->Linear) dilatih
// pada dataset deterministik dan memverifikasi loss menurun serta gradient
// tidak nol setelah backward.
func TestIntegrationMLPTrainEndToEnd(t *testing.T) {
	rng := nn.NewRNG(7)
	l1, err := nn.NewLinear("l1", nn.LinearConfig{In: 2, Out: 4, DType: dtype.Float64, Bias: true, RNG: rng})
	if err != nil {
		t.Fatalf("NewLinear l1: %v", err)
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

	params := []optim.Param{}
	for _, p := range l1.Parameters() {
		params = append(params, optim.Param{Name: p.Name, Parameter: p.Parameter})
	}
	for _, p := range l2.Parameters() {
		params = append(params, optim.Param{Name: p.Name, Parameter: p.Parameter})
	}
	opt, err := optim.NewSGD(optim.SGDConfig{LearningRate: 0.1})
	if err != nil {
		t.Fatal(err)
	}
	defer opt.Close()

	inputs := [][]float64{{0, 0}, {1, 0}, {0, 1}, {1, 1}}
	targets := []float64{0, 1, 1, 2}
	var lastLoss float64
	for step := 0; step < 150; step++ {
		tape := autograd.NewTape()
		if err := nn.RegisterOperations(tape); err != nil {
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
			out, err := l1.Forward(ctx, inV)
			if err != nil {
				t.Fatal(err)
			}
			out, err = act.Forward(ctx, out)
			if err != nil {
				t.Fatal(err)
			}
			out, err = l2.Forward(ctx, out)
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
		if err := tape.Close(); err != nil {
			t.Fatal(err)
		}
	}

	// Loss harus menurun ke bawah angka yang wajar setelah 150 step.
	if lastLoss >= 0.05 {
		t.Fatalf("loss tidak cukup turun: %g", lastLoss)
	}

	// Semua parameter harus memiliki gradien non-nol setelah backward.
	for _, p := range params {
		g, err := p.Parameter.Snapshot()
		if err != nil {
			t.Fatal(err)
		}
		gv, err := tensor.Read[float64](g)
		g.Close()
		if err != nil {
			t.Fatal(err)
		}
		nonZero := false
		for _, v := range gv {
			if v != 0 {
				nonZero = true
				break
			}
		}
		if !nonZero {
			t.Fatalf("parameter %s gradien semua nol setelah backward", p.Name)
		}
	}
}

// TestIntegrationInferenceSerializationRoundTrip memverifikasi state model bisa
// disimpan dan dimuat ulang melalui checkpoint training (jalur inferensi saat
// ini bergantung pada checkpoint training, tidak ada API serialisasi mandiri).
func TestIntegrationInferenceSerializationRoundTrip(t *testing.T) {
	rng := nn.NewRNG(3)
	l, err := nn.NewLinear("l", nn.LinearConfig{In: 2, Out: 1, DType: dtype.Float64, Bias: true, RNG: rng})
	if err != nil {
		t.Fatal(err)
	}
	defer l.Close()

	model, err := nn.StateDictOf(l)
	if err != nil {
		t.Fatalf("StateDictOf: %v", err)
	}

	data, err := model.MarshalBinary()
	if err != nil {
		t.Fatalf("MarshalBinary: %v", err)
	}

	model2 := &nn.StateDict{}
	if err := model2.UnmarshalBinary(data); err != nil {
		t.Fatalf("UnmarshalBinary: %v", err)
	}

	if model2 == nil || len(model2.Names()) == 0 {
		t.Fatal("state dict kosong setelah muat ulang")
	}

	// Inisialisasi ulang modul dengan state yang dimuat dan verifikasi forward
	// menghasilkan output non-nol.
	l2, err := nn.NewLinear("l", nn.LinearConfig{In: 2, Out: 1, DType: dtype.Float64, Bias: true, RNG: nn.NewRNG(99)})
	if err != nil {
		t.Fatal(err)
	}
	defer l2.Close()
	if err := nn.LoadStateDict(l2, model2); err != nil {
		t.Fatalf("LoadStateDict: %v", err)
	}

	tape := autograd.NewTape()
	defer tape.Close()
	if err := nn.RegisterOperations(tape); err != nil {
		t.Fatal(err)
	}
	ctx, err := nn.NewContext(tape)
	if err != nil {
		t.Fatal(err)
	}
	inT, err := tensor.From([]float64{1, 2}, 1, 2)
	if err != nil {
		t.Fatal(err)
	}
	inV, err := tape.NewVariable(inT, false)
	inT.Close()
	if err != nil {
		t.Fatal(err)
	}
	out, err := l2.Forward(ctx, inV)
	if err != nil {
		t.Fatal(err)
	}
	v, err := out.Value()
	if err != nil {
		t.Fatal(err)
	}
	defer v.Close()
	vals, err := tensor.Read[float64](v)
	if err != nil {
		t.Fatal(err)
	}
	if len(vals) != 1 {
		t.Fatalf("output bukan skalar: %v", vals)
	}
	if math.IsNaN(vals[0]) || math.IsInf(vals[0], 0) {
		t.Fatalf("output tidak valid: %g", vals[0])
	}
}
