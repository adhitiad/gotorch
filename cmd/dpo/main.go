// Command dpo menjalankan contoh Direct Preference Optimization Go-only dengan
// model MLP kecil dan loop training manual. Tidak ada dependensi Python atau
// CGo.
package main

import (
	"context"
	"fmt"
	"log"
	"math"

	"github.com/adhitiad/gotorch/src/autograd"
	"github.com/adhitiad/gotorch/src/dtype"
	"github.com/adhitiad/gotorch/src/nn"
	"github.com/adhitiad/gotorch/src/optim"
	"github.com/adhitiad/gotorch/src/tensor"
)

// dpoModel adalah model MLP kecil yang menghasilkan satu logit scalar.
type dpoModel struct {
	*nn.ModuleBase
	fc1  *nn.Linear
	relu *nn.Activation
	fc2  *nn.Linear
}

func newDPOModel(rngSeed int64) (*dpoModel, error) {
	base, err := nn.NewModule("dpo_mlp")
	if err != nil {
		return nil, err
	}
	rng := nn.NewRNG(rngSeed)
	fc1, err := nn.NewLinear("fc1", nn.LinearConfig{In: 4, Out: 8, DType: dtype.Float32, Bias: true, RNG: rng})
	if err != nil {
		return nil, err
	}
	relu, err := nn.NewReLU("relu")
	if err != nil {
		return nil, err
	}
	fc2, err := nn.NewLinear("fc2", nn.LinearConfig{In: 8, Out: 1, DType: dtype.Float32, Bias: true, RNG: rng})
	if err != nil {
		return nil, err
	}
	if err := base.RegisterModule(fc1); err != nil {
		return nil, err
	}
	if err := base.RegisterModule(relu); err != nil {
		return nil, err
	}
	if err := base.RegisterModule(fc2); err != nil {
		return nil, err
	}
	return &dpoModel{ModuleBase: base, fc1: fc1, relu: relu, fc2: fc2}, nil
}

func (m *dpoModel) Forward(ctx *nn.Context, input *autograd.Variable) (*autograd.Variable, error) {
	h, err := m.fc1.Forward(ctx, input)
	if err != nil {
		return nil, err
	}
	h, err = m.relu.Forward(ctx, h)
	if err != nil {
		return nil, err
	}
	return m.fc2.Forward(ctx, h)
}

func featuresFromTokens(ids []int64) []float32 {
	features := make([]float32, 4)
	for i := 0; i < 4; i++ {
		if i < len(ids) {
			features[i] = float32(ids[i]) / 100.0
		}
	}
	return features
}

func sigmoid(x float64) float64 {
	return 1.0 / (1.0 + math.Exp(-x))
}

func main() {
	if err := run(context.Background()); err != nil {
		log.Fatalf("dpo: %v", err)
	}
}

func run(ctx context.Context) error {
	tape := autograd.NewTape()
	defer tape.Close()

	ctxNn, err := nn.NewContext(tape)
	if err != nil {
		return fmt.Errorf("NewContext: %w", err)
	}
	if err := nn.RegisterOperations(tape); err != nil {
		return fmt.Errorf("RegisterOperations: %w", err)
	}

	policy, err := newDPOModel(42)
	if err != nil {
		return fmt.Errorf("newDPOModel(policy): %w", err)
	}
	defer policy.Close()

	ref, err := newDPOModel(7)
	if err != nil {
		return fmt.Errorf("newDPOModel(ref): %w", err)
	}
	defer ref.Close()

	opt, err := optim.NewSGD(optim.SGDConfig{LearningRate: 0.01})
	if err != nil {
		return fmt.Errorf("NewSGD: %w", err)
	}
	defer opt.Close()

	beta := 0.1

	// Fixture dataset: pasangan preferred (chosen) dan dispreferred (rejected).
	type pair struct {
		chosen   []int64
		rejected []int64
	}
	samples := []pair{
		{[]int64{1, 2, 3}, []int64{4, 5}},
		{[]int64{6, 7}, []int64{8, 9}},
	}

	epochs := 3
	for epoch := 1; epoch <= epochs; epoch++ {
		var epochLoss float64
		for _, s := range samples {
			if err := ctx.Err(); err != nil {
				return err
			}

			// Forward policy pada chosen dan rejected.
			policyChosen, err := forwardScalar(ctxNn, tape, policy, s.chosen)
			if err != nil {
				return err
			}
			policyRejected, err := forwardScalar(ctxNn, tape, policy, s.rejected)
			if err != nil {
				return err
			}

			// Forward ref (tanpa gradien) pada chosen dan rejected.
			refChosen, err := forwardScalar(ctxNn, tape, ref, s.chosen)
			if err != nil {
				return err
			}
			refRejected, err := forwardScalar(ctxNn, tape, ref, s.rejected)
			if err != nil {
				return err
			}

			// Baca nilai scalar.
			pcVal := scalarVar(policyChosen)
			prVal := scalarVar(policyRejected)
			rcVal := scalarVar(refChosen)
			rrVal := scalarVar(refRejected)

			// DPO loss: -log(sigmoid(beta * ((pc - rc) - (pr - rr))))
			logRatio := beta * ((pcVal - rcVal) - (prVal - rrVal))
			loss := -math.Log(sigmoid(logRatio))
			epochLoss += loss

			// Gradient w.r.t. policy logits: dLoss/d(pc) = -beta*(1-sigmoid),
			// dLoss/d(pr) = beta*(1-sigmoid).
			s := sigmoid(logRatio)
			gradPc := -beta * (1 - s)
			gradPr := beta * (1 - s)

			// Backward chosen.
			gradTensor, err := tensor.NewTensor(dtype.Float32, int64(1), int64(1))
			if err != nil {
				return err
			}
			if err := tensor.Write(gradTensor, []float32{float32(gradPc)}); err != nil {
				gradTensor.Close()
				return err
			}
			if err := tape.BackwardWithGradient(ctx, policyChosen, gradTensor); err != nil {
				gradTensor.Close()
				return err
			}
			gradTensor.Close()

			// Backward rejected.
			gradTensor, err = tensor.NewTensor(dtype.Float32, int64(1), int64(1))
			if err != nil {
				return err
			}
			if err := tensor.Write(gradTensor, []float32{float32(gradPr)}); err != nil {
				gradTensor.Close()
				return err
			}
			if err := tape.BackwardWithGradient(ctx, policyRejected, gradTensor); err != nil {
				gradTensor.Close()
				return err
			}
			gradTensor.Close()

			// Optimizer step pada parameter policy.
			params := make([]optim.Param, 0)
			for _, named := range policy.Parameters() {
				params = append(params, optim.Param{Name: named.Name, Parameter: named.Parameter})
			}
			if err := opt.Step(ctxNn, params); err != nil {
				return err
			}
			if err := tape.ZeroGrad(); err != nil {
				return err
			}
		}
		fmt.Printf("  epoch %d: avg_loss=%g\n", epoch, epochLoss/float64(len(samples)))
	}

	fmt.Printf("DPO done: %d epochs over %d pairs, beta=%g\n", epochs, len(samples), beta)
	return nil
}

func forwardScalar(ctx *nn.Context, tape *autograd.Tape, model *dpoModel, ids []int64) (*autograd.Variable, error) {
	feat := featuresFromTokens(ids)
	t, err := tensor.NewTensor(dtype.Float32, int64(1), int64(4))
	if err != nil {
		return nil, err
	}
	if err := tensor.Write(t, feat); err != nil {
		t.Close()
		return nil, err
	}
	v, err := tape.NewVariable(t, false)
	if err != nil {
		t.Close()
		return nil, err
	}
	return model.Forward(ctx, v)
}

func scalarVar(v *autograd.Variable) float64 {
	t, err := v.Value()
	if err != nil {
		return 0
	}
	defer t.Close()
	vals, err := tensor.Read[float32](t)
	if err != nil || len(vals) == 0 {
		return 0
	}
	return float64(vals[0])
}
