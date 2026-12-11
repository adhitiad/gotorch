package main

import (
	"context"
	"fmt"
	"io"
	"math"
	"os"
	"path/filepath"

	"github.com/adhitiad/gotorch/src/nn"
	"github.com/adhitiad/gotorch/src/tensor"
	"github.com/adhitiad/gotorch/src/training"
)

const (
	trainingEpochs    = 6
	trainingBatches   = 4
	trainingRate      = 0.1
	trainingMaxLoss   = 0.01
	trainingSeed      = int64(7)
	trainingTolerance = 0.02
)

var (
	trainingInputs  = []float32{0, 1, 2, 3}
	trainingTargets = []float32{1, 3, 5, 7}
)

// exampleLoss menghitung MSE dari model linear y = weight*x + bias.
func exampleLoss(weight, bias float32) float64 {
	var total float64
	for i, input := range trainingInputs {
		diff := float64(weight*input + bias - trainingTargets[i])
		total += diff * diff
	}
	return total / float64(len(trainingInputs))
}

func runTraining(out io.Writer) error {
	ctx := context.Background()
	config, err := training.NewConfig(trainingEpochs, trainingRate)
	if err != nil {
		return fmt.Errorf("NewConfig: %w", err)
	}
	config.Seed = trainingSeed
	fmt.Fprintf(out, "stage=1 epochs=%d batches=%d learning_rate=%g seed=%d\n",
		config.Epochs, int64(trainingBatches), config.LearningRate, config.Seed)

	var weight, bias float32
	step := func(ctx context.Context, _ int, _ int64) (float64, error) {
		if err := ctx.Err(); err != nil {
			return 0, err
		}
		var gradWeight, gradBias float64
		for i, input := range trainingInputs {
			diff := float64(weight*input + bias - trainingTargets[i])
			gradWeight += 2 * diff * float64(input)
			gradBias += 2 * diff
		}
		scale := config.LearningRate / float64(len(trainingInputs))
		weight = float32(float64(weight) - scale*gradWeight)
		bias = float32(float64(bias) - scale*gradBias)
		return exampleLoss(weight, bias), nil
	}

	metrics := training.NewMetricSet(training.NewLossMetric())
	loop, err := training.NewTrainLoop(config.Epochs, int64(trainingBatches), step, metrics, nil)
	if err != nil {
		return fmt.Errorf("NewTrainLoop: %w", err)
	}
	result, err := loop.Run(ctx)
	if err != nil {
		return fmt.Errorf("run: %w", err)
	}
	if result.FinalLoss > trainingMaxLoss {
		return fmt.Errorf("final loss %g exceeds tolerance %g", result.FinalLoss, trainingMaxLoss)
	}
	fmt.Fprintf(out, "stage=2 epochs=%d final_loss=%.4f converged=true\n", result.EpochsCompleted, result.FinalLoss)

	state := nn.NewStateDict()
	defer state.Close()
	weightTensor, err := tensor.From([]float32{weight}, 1)
	if err != nil {
		return fmt.Errorf("weight tensor: %w", err)
	}
	if err := state.Put("weight", weightTensor); err != nil {
		weightTensor.Close()
		return fmt.Errorf("put weight: %w", err)
	}
	weightTensor.Close()
	biasTensor, err := tensor.From([]float32{bias}, 1)
	if err != nil {
		return fmt.Errorf("bias tensor: %w", err)
	}
	if err := state.Put("bias", biasTensor); err != nil {
		biasTensor.Close()
		return fmt.Errorf("put bias: %w", err)
	}
	biasTensor.Close()

	dir, err := os.MkdirTemp("", "gotorch-example-training-")
	if err != nil {
		return fmt.Errorf("MkdirTemp: %w", err)
	}
	defer os.RemoveAll(dir)
	checkpointPath := filepath.Join(dir, "training.bin")
	stepCount := int64(trainingEpochs*trainingBatches - 1)
	if err := training.SaveResumePoint(checkpointPath, int64(result.EpochsCompleted), stepCount,
		config.LearningRate, config.Seed, 0, 0, config.LearningRate, state, nil,
		map[string]string{"example": "training"}); err != nil {
		return fmt.Errorf("SaveResumePoint: %w", err)
	}

	resume, err := training.NewResumeManager(checkpointPath).Resume()
	if err != nil {
		return fmt.Errorf("resume: %w", err)
	}
	if !resume.Resumed || resume.Checkpoint == nil {
		return fmt.Errorf("checkpoint was not restored")
	}
	fmt.Fprintf(out, "stage=3 resumed=%t checkpoint_epoch=%d next_epoch=%d\n",
		resume.Resumed, resume.Checkpoint.Epoch, resume.EpochFollowing)

	restoredWeight, err := readFloat32State(resume.Checkpoint.Model, "weight")
	if err != nil {
		return err
	}
	restoredBias, err := readFloat32State(resume.Checkpoint.Model, "bias")
	if err != nil {
		return err
	}
	if math.Abs(float64(restoredWeight)-2) > trainingTolerance ||
		math.Abs(float64(restoredBias)-1) > trainingTolerance {
		return fmt.Errorf("restored parameters %g,%g are outside tolerance of 2,1", restoredWeight, restoredBias)
	}
	fmt.Fprintf(out, "stage=4 restored_weight=%.4f restored_bias=%.4f\n", restoredWeight, restoredBias)
	return nil
}

// readFloat32State mengambil satu skalar float32 dari state checkpoint.
func readFloat32State(state *nn.StateDict, name string) (float32, error) {
	value, err := state.Get(name)
	if err != nil {
		return 0, fmt.Errorf("get %s: %w", name, err)
	}
	defer value.Close()
	values, err := tensor.Read[float32](value)
	if err != nil {
		return 0, fmt.Errorf("read %s: %w", name, err)
	}
	if len(values) != 1 {
		return 0, fmt.Errorf("state %s has %d values, expected 1", name, len(values))
	}
	return values[0], nil
}
