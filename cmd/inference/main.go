// Command inference menjalankan contoh inferensi Go-only dengan model
// MLP kecil: Linear(4,8) -> ReLU -> Linear(8,1). Tidak ada dependensi Python
// atau CGo; semua komputasi dilakukan oleh GoTorch murni.
package main

import (
	"context"
	"fmt"
	"log"

	"github.com/adhitiad/gotorch/src/autograd"
	"github.com/adhitiad/gotorch/src/dtype"
	"github.com/adhitiad/gotorch/src/nn"
	"github.com/adhitiad/gotorch/src/tensor"
)

// mlp adalah model 2 lapis: Linear -> ReLU -> Linear.
type mlp struct {
	*nn.ModuleBase
	fc1  *nn.Linear
	relu *nn.Activation
	fc2  *nn.Linear
}

func newMLP(rngSeed int64) (*mlp, error) {
	base, err := nn.NewModule("mlp")
	if err != nil {
		return nil, err
	}
	rng := nn.NewRNG(rngSeed)
	fc1, err := nn.NewLinear("fc1", nn.LinearConfig{
		In:    4,
		Out:   8,
		DType: dtype.Float32,
		Bias:  true,
		RNG:   rng,
	})
	if err != nil {
		return nil, err
	}
	relu, err := nn.NewReLU("relu")
	if err != nil {
		return nil, err
	}
	fc2, err := nn.NewLinear("fc2", nn.LinearConfig{
		In:    8,
		Out:   1,
		DType: dtype.Float32,
		Bias:  true,
		RNG:   rng,
	})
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
	return &mlp{ModuleBase: base, fc1: fc1, relu: relu, fc2: fc2}, nil
}

func (m *mlp) Forward(ctx *nn.Context, input *autograd.Variable) (*autograd.Variable, error) {
	h, err := m.fc1.Forward(ctx, input)
	if err != nil {
		return nil, err
	}
	h, err = m.relu.Forward(ctx, h)
	if err != nil {
		return nil, err
	}
	out, err := m.fc2.Forward(ctx, h)
	if err != nil {
		return nil, err
	}
	return out, nil
}

func main() {
	if err := run(context.Background()); err != nil {
		log.Fatalf("inference: %v", err)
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

	model, err := newMLP(42)
	if err != nil {
		return fmt.Errorf("newMLP: %w", err)
	}
	defer model.Close()

	// Input batch: 2 sampel, masing-masing 4 fitur.
	inputTensor, err := tensor.NewTensor(dtype.Float32, int64(2), int64(4))
	if err != nil {
		return fmt.Errorf("NewTensor: %w", err)
	}
	if err := tensor.Write(inputTensor, []float32{
		0.5, -0.5, 1.0, 0.25,
		-1.0, 0.75, -0.25, 0.5,
	}); err != nil {
		inputTensor.Close()
		return fmt.Errorf("write: %w", err)
	}
	inputVar, err := tape.NewVariable(inputTensor, false)
	if err != nil {
		inputTensor.Close()
		return fmt.Errorf("NewVariable: %w", err)
	}

	outputVar, err := model.Forward(ctxNn, inputVar)
	if err != nil {
		return fmt.Errorf("Forward: %w", err)
	}

	outputTensor, err := outputVar.Value()
	if err != nil {
		return fmt.Errorf("value: %w", err)
	}
	values, err := tensor.Read[float32](outputTensor)
	outputTensor.Close()
	if err != nil {
		return fmt.Errorf("read: %w", err)
	}

	fmt.Println("Inference output (2 samples x 1 logit):")
	for i, v := range values {
		fmt.Printf("  sample %d: %g\n", i, v)
	}
	return nil
}
