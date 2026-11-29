// Command sft menjalankan contoh Supervised Fine-Tuning Go-only dengan model
// MLP kecil dan loop training manual (MSE loss). Tidak ada dependensi Python
// atau CGo.
package main

import (
	"context"
	"fmt"
	"log"

	"github.com/adhitiad/gotorch/src/autograd"
	"github.com/adhitiad/gotorch/src/dtype"
	"github.com/adhitiad/gotorch/src/nn"
	"github.com/adhitiad/gotorch/src/optim"
	"github.com/adhitiad/gotorch/src/tensor"
)

// sftModel adalah model MLP kecil: Linear(4,8) -> ReLU -> Linear(8,2).
type sftModel struct {
	*nn.ModuleBase
	fc1  *nn.Linear
	relu *nn.Activation
	fc2  *nn.Linear
}

func newSFTModel(rngSeed int64) (*sftModel, error) {
	base, err := nn.NewModule("sft_mlp")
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
	fc2, err := nn.NewLinear("fc2", nn.LinearConfig{In: 8, Out: 4, DType: dtype.Float32, Bias: true, RNG: rng})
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
	return &sftModel{ModuleBase: base, fc1: fc1, relu: relu, fc2: fc2}, nil
}

func (m *sftModel) Forward(ctx *nn.Context, input *autograd.Variable) (*autograd.Variable, error) {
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

// featuresFromTokens mengubah token IDs menjadi fitur float32 (4 dimensi).
func featuresFromTokens(ids []int64) []float32 {
	features := make([]float32, 4)
	for i := 0; i < 4; i++ {
		if i < len(ids) {
			features[i] = float32(ids[i]) / 100.0
		}
	}
	return features
}

func main() {
	if err := run(context.Background()); err != nil {
		log.Fatalf("sft: %v", err)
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

	model, err := newSFTModel(42)
	if err != nil {
		return fmt.Errorf("newSFTModel: %w", err)
	}
	defer model.Close()

	opt, err := optim.NewSGD(optim.SGDConfig{LearningRate: 0.01})
	if err != nil {
		return fmt.Errorf("NewSGD: %w", err)
	}
	defer opt.Close()

	// Fixture dataset: pasangan (input tokens, target tokens).
	type pair struct {
		in  []int64
		tgt []int64
	}
	samples := []pair{
		{[]int64{1, 2, 3}, []int64{4, 5}},
		{[]int64{6, 7}, []int64{8}},
	}

	epochs := 3
	for epoch := 1; epoch <= epochs; epoch++ {
		var epochLoss float64
		for _, s := range samples {
			if err := ctx.Err(); err != nil {
				return err
			}

			// Input features dari token input.
			inFeat := featuresFromTokens(s.in)
			inTensor, err := tensor.NewTensor(dtype.Float32, int64(1), int64(4))
			if err != nil {
				return err
			}
			if err := tensor.Write(inTensor, inFeat); err != nil {
				inTensor.Close()
				return err
			}
			inVar, err := tape.NewVariable(inTensor, false)
			if err != nil {
				inTensor.Close()
				return err
			}

			// Target features dari token target.
			tgtFeat := featuresFromTokens(s.tgt)
			tgtTensor, err := tensor.NewTensor(dtype.Float32, int64(1), int64(4))
			if err != nil {
				return err
			}
			if err := tensor.Write(tgtTensor, tgtFeat); err != nil {
				tgtTensor.Close()
				return err
			}

			// Forward.
			outVar, err := model.Forward(ctxNn, inVar)
			if err != nil {
				tgtTensor.Close()
				return err
			}
			outTensor, err := outVar.Value()
			if err != nil {
				tgtTensor.Close()
				return err
			}
			outVals, err := tensor.Read[float32](outTensor)
			outTensor.Close()
			tgtTensor.Close()
			if err != nil {
				return err
			}

			// MSE loss dan gradient sederhana: dLoss/dOut = 2*(out - tgt) / n.
			loss := 0.0
			grad := make([]float32, len(outVals))
			n := float64(len(outVals))
			for i, v := range outVals {
				t := float32(tgtFeat[min(i, len(tgtFeat)-1)])
				diff := float64(v) - float64(t)
				loss += diff * diff
				grad[i] = float32(2 * diff / n)
			}
			loss /= n
			epochLoss += loss

			// Backward dengan gradient seed.
			gradTensor, err := tensor.NewTensor(dtype.Float32, int64(1), int64(len(grad)))
			if err != nil {
				return err
			}
			if err := tensor.Write(gradTensor, grad); err != nil {
				gradTensor.Close()
				return err
			}
			if err := tape.BackwardWithGradient(ctx, outVar, gradTensor); err != nil {
				gradTensor.Close()
				return err
			}
			gradTensor.Close()

			// Optimizer step pada semua parameter model.
			params := make([]optim.Param, 0)
			for _, named := range model.Parameters() {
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

	fmt.Printf("SFT done: %d epochs over %d samples\n", epochs, len(samples))
	return nil
}

func min(a, b int) int {
	if a < b {
		return a
	}
	return b
}
