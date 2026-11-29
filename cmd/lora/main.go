// Command lora menjalankan contoh Low-Rank Adaptation (LoRA) Go-only dengan
// layer Linear yang dibungkus adapter LoRA. Tidak ada dependensi Python atau
// CGo.
package main

import (
	"context"
	"fmt"
	"log"
	"math/rand"

	"github.com/adhitiad/gotorch/src/autograd"
	"github.com/adhitiad/gotorch/src/dtype"
	"github.com/adhitiad/gotorch/src/nn"
	"github.com/adhitiad/gotorch/src/optim"
	"github.com/adhitiad/gotorch/src/peft"
	"github.com/adhitiad/gotorch/src/tensor"
)

func main() {
	if err := run(context.Background()); err != nil {
		log.Fatalf("lora: %v", err)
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

	// Base Linear(4, 2) — bobotnya dibekukan; hanya parameter LoRA yang di-train.
	base, err := nn.NewLinear("base", nn.LinearConfig{
		In:    4,
		Out:   2,
		DType: dtype.Float32,
		Bias:  true,
		RNG:   nn.NewRNG(42),
	})
	if err != nil {
		return fmt.Errorf("NewLinear: %w", err)
	}
	// Bekukan base: semua parameter base tidak memerlukan gradien.
	if err := peft.Freeze(base); err != nil {
		return fmt.Errorf("Freeze: %w", err)
	}

	// Buat adapter LoRA dan bungkus base.
	adapter, err := peft.NewAdapter("lora_adapter")
	if err != nil {
		return fmt.Errorf("NewAdapter: %w", err)
	}
	lora, err := adapter.WrapLinear("lora_fc", base, peft.LoRAConfig{
		Rank:  1,
		Alpha: 2.0,
		DType: dtype.Float32,
		RNG:   rand.New(rand.NewSource(7)),
	})
	if err != nil {
		return fmt.Errorf("WrapLinear: %w", err)
	}

	// Kumpulkan parameter yang bisa di-train (hanya A dan B LoRA).
	trainable, err := peft.TrainableParameters(adapter)
	if err != nil {
		return fmt.Errorf("TrainableParameters: %w", err)
	}
	if len(trainable) == 0 {
		return fmt.Errorf("no trainable parameters")
	}

	opt, err := optim.NewSGD(optim.SGDConfig{LearningRate: 0.01})
	if err != nil {
		return fmt.Errorf("NewSGD: %w", err)
	}
	defer opt.Close()

	params := make([]optim.Param, 0, len(trainable))
	for _, named := range trainable {
		params = append(params, optim.Param{Name: named.Name, Parameter: named.Parameter})
	}

	// Input batch: 2 sampel, 4 fitur.
	inputTensor, err := tensor.NewTensor(dtype.Float32, int64(2), int64(4))
	if err != nil {
		return fmt.Errorf("NewTensor: %w", err)
	}
	if err := tensor.Write(inputTensor, []float32{
		0.5, -0.5, 1.0, 0.25,
		-1.0, 0.75, -0.25, 0.5,
	}); err != nil {
		inputTensor.Close()
		return fmt.Errorf("Write: %w", err)
	}
	inputVar, err := tape.NewVariable(inputTensor, false)
	if err != nil {
		inputTensor.Close()
		return fmt.Errorf("NewVariable: %w", err)
	}

	// Forward melalui LoRA (base + delta B@A).
	outVar, err := lora.Forward(ctxNn, inputVar)
	if err != nil {
		return fmt.Errorf("Forward: %w", err)
	}
	outTensor, err := outVar.Value()
	if err != nil {
		return fmt.Errorf("Value: %w", err)
	}
	outVals, err := tensor.Read[float32](outTensor)
	outTensor.Close()
	if err != nil {
		return fmt.Errorf("Read: %w", err)
	}

	// Loss sederhana: jumlah kuadrat output.
	loss := 0.0
	grad := make([]float32, len(outVals))
	for i, v := range outVals {
		loss += float64(v) * float64(v)
		grad[i] = 2 * float32(v)
	}
	loss /= float64(len(outVals))

	// Backward.
	gradTensor, err := tensor.NewTensor(dtype.Float32, int64(2), int64(2))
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

	// Optimizer step hanya pada parameter LoRA.
	if err := opt.Step(ctxNn, params); err != nil {
		return err
	}
	if err := tape.ZeroGrad(); err != nil {
		return err
	}

	fmt.Printf("LoRA done: trainable=%d loss=%g output=[%v]\n",
		len(trainable), loss, outVals)
	return nil
}
