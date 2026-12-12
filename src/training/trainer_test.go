package training

import (
	"context"
	"errors"
	"math"
	"testing"
	"time"

	"github.com/adhitiad/gotorch/src/errs"
)

func approxEqual(a, b float64) bool {
	return math.Abs(a-b) < 1e-9
}

func TestNewTrainerValidation(t *testing.T) {
	// Nil config.
	if _, err := NewTrainer(nil, nil, nil, 1); !errors.Is(err, errs.ErrInvalidArgument) {
		t.Fatalf("nil config: %v", err)
	}

	// Nil step.
	cfg, _ := NewConfig(3, 0.01)
	if _, err := NewTrainer(cfg, nil, nil, 1); !errors.Is(err, errs.ErrInvalidArgument) {
		t.Fatalf("nil step: %v", err)
	}

	// Zero epochs.
	if _, err := NewTrainer(&Config{Epochs: 0, LearningRate: 0.01}, nil, nil, 1); !errors.Is(err, errs.ErrInvalidArgument) {
		t.Fatalf("zero epochs accepted: %v", err)
	}

	// Negative epochs.
	if _, err := NewTrainer(&Config{Epochs: -1, LearningRate: 0.01}, nil, nil, 1); !errors.Is(err, errs.ErrInvalidArgument) {
		t.Fatalf("negative epochs accepted: %v", err)
	}

	// Zero learning rate.
	if _, err := NewTrainer(&Config{Epochs: 3, LearningRate: 0}, nil, nil, 1); !errors.Is(err, errs.ErrInvalidArgument) {
		t.Fatalf("zero learning rate accepted: %v", err)
	}

	// Negative learning rate.
	if _, err := NewTrainer(&Config{Epochs: 3, LearningRate: -0.01}, nil, nil, 1); !errors.Is(err, errs.ErrInvalidArgument) {
		t.Fatalf("negative learning rate accepted: %v", err)
	}

	// Zero numBatches.
	if _, err := NewTrainer(cfg, nil, nil, 0); !errors.Is(err, errs.ErrInvalidArgument) {
		t.Fatalf("zero numBatches accepted: %v", err)
	}

	// Negative numBatches.
	if _, err := NewTrainer(cfg, nil, nil, -1); !errors.Is(err, errs.ErrInvalidArgument) {
		t.Fatalf("negative numBatches accepted: %v", err)
	}
}

func TestNewTrainerSuccess(t *testing.T) {
	cfg, err := NewConfig(3, 0.01)
	if err != nil {
		t.Fatalf("NewConfig: %v", err)
	}
	step := func(ctx context.Context, epoch int, batchIndex int64) (float64, error) { return 0.5, nil }
	cb := &countingCallback{}
	trainer, err := NewTrainer(cfg, step, cb, 2)
	if err != nil {
		t.Fatalf("NewTrainer: %v", err)
	}
	if trainer.Config() == cfg {
		t.Fatal("Config() returned the caller's pointer, want a copy (bug hunt 2026-12-12)")
	}
	if *trainer.Config() != *cfg {
		t.Fatalf("Config() = %+v, want equal values %+v", *trainer.Config(), *cfg)
	}
}

func TestTrainSimpleLoop(t *testing.T) {
	cfg, err := NewConfig(2, 0.01)
	if err != nil {
		t.Fatalf("NewConfig: %v", err)
	}
	step := func(ctx context.Context, epoch int, batchIndex int64) (float64, error) {
		return float64(epoch) + 0.1*float64(batchIndex), nil
	}
	cb := &countingCallback{}
	trainer, err := NewTrainer(cfg, step, cb, 3)
	if err != nil {
		t.Fatalf("NewTrainer: %v", err)
	}

	result, err := trainer.Train(context.Background())
	if err != nil {
		t.Fatalf("Train: %v", err)
	}

	if result.EpochsCompleted != 2 {
		t.Fatalf("EpochsCompleted = %d, want 2", result.EpochsCompleted)
	}
	if !approxEqual(result.FinalLoss, 2.1) {
		t.Fatalf("FinalLoss = %g, want 2.1", result.FinalLoss)
	}
	if len(result.EpochResults) != 2 {
		t.Fatalf("len(EpochResults) = %d, want 2", len(result.EpochResults))
	}

	// Epoch 1: avg of 1.0, 1.1, 1.2 = 1.1
	if result.EpochResults[0].Epoch != 1 {
		t.Fatalf("EpochResults[0].Epoch = %d, want 1", result.EpochResults[0].Epoch)
	}
	if !approxEqual(result.EpochResults[0].Loss, 1.1) {
		t.Fatalf("EpochResults[0].Loss = %g, want 1.1", result.EpochResults[0].Loss)
	}
	if result.EpochResults[0].BatchCount != 3 {
		t.Fatalf("EpochResults[0].BatchCount = %d, want 3", result.EpochResults[0].BatchCount)
	}

	// Epoch 2: avg of 2.0, 2.1, 2.2 = 2.1
	if result.EpochResults[1].Epoch != 2 {
		t.Fatalf("EpochResults[1].Epoch = %d, want 2", result.EpochResults[1].Epoch)
	}
	if !approxEqual(result.EpochResults[1].Loss, 2.1) {
		t.Fatalf("EpochResults[1].Loss = %g, want 2.1", result.EpochResults[1].Loss)
	}
	if result.EpochResults[1].BatchCount != 3 {
		t.Fatalf("EpochResults[1].BatchCount = %d, want 3", result.EpochResults[1].BatchCount)
	}

	// Check callback invocations.
	trainStart, trainEnd, epStart, epEnd, batchStart, batchEnd := cb.snapshot()
	if trainStart != 1 {
		t.Fatalf("OnTrainStart called %d times, want 1", trainStart)
	}
	if trainEnd != 1 {
		t.Fatalf("OnTrainEnd called %d times, want 1", trainEnd)
	}
	if len(epStart) != 2 || epStart[0] != 1 || epStart[1] != 2 {
		t.Fatalf("OnEpochStart epochs = %v, want [1 2]", epStart)
	}
	if len(epEnd) != 2 || epEnd[0] != 1 || epEnd[1] != 2 {
		t.Fatalf("OnEpochEnd epochs = %v, want [1 2]", epEnd)
	}
	if len(batchStart) != 6 {
		t.Fatalf("OnBatchStart called %d times, want 6", len(batchStart))
	}
	if len(batchEnd) != 6 {
		t.Fatalf("OnBatchEnd called %d times, want 6", len(batchEnd))
	}
	// Check batch loss values for epoch 1: 1.0, 1.1, 1.2
	if !approxEqual(batchEnd[0][2], 1.0) || !approxEqual(batchEnd[1][2], 1.1) || !approxEqual(batchEnd[2][2], 1.2) {
		t.Fatalf("batch losses epoch 1 = %v, want [1.0 1.1 1.2]", batchEnd[:3])
	}
}

func TestTrainContextCancellation(t *testing.T) {
	cfg, err := NewConfig(5, 0.01)
	if err != nil {
		t.Fatalf("NewConfig: %v", err)
	}
	step := func(ctx context.Context, epoch int, batchIndex int64) (float64, error) {
		return 0.5, nil
	}
	cb := &countingCallback{}
	trainer, err := NewTrainer(cfg, step, cb, 2)
	if err != nil {
		t.Fatalf("NewTrainer: %v", err)
	}

	ctx, cancel := context.WithCancel(context.Background())
	cancel()

	result, err := trainer.Train(ctx)
	if err == nil {
		t.Fatal("expected context cancellation error")
	}
	if !errors.Is(err, context.Canceled) {
		t.Fatalf("expected context.Canceled, got %v", err)
	}
	if result.EpochsCompleted != 0 {
		t.Fatalf("EpochsCompleted = %d, want 0", result.EpochsCompleted)
	}
}

func TestTrainStepError(t *testing.T) {
	cfg, err := NewConfig(3, 0.01)
	if err != nil {
		t.Fatalf("NewConfig: %v", err)
	}
	callCount := 0
	step := func(ctx context.Context, epoch int, batchIndex int64) (float64, error) {
		callCount++
		if callCount == 2 {
			return 0, errors.New("simulated step error")
		}
		return 0.5, nil
	}
	cb := &countingCallback{}
	trainer, err := NewTrainer(cfg, step, cb, 2)
	if err != nil {
		t.Fatalf("NewTrainer: %v", err)
	}

	result, err := trainer.Train(context.Background())
	if err == nil {
		t.Fatal("expected step error")
	}
	if err.Error() != "simulated step error" {
		t.Fatalf("unexpected error: %v", err)
	}
	if result.EpochsCompleted != 0 {
		t.Fatalf("EpochsCompleted = %d, want 0", result.EpochsCompleted)
	}
}

func TestTrainNilTrainer(t *testing.T) {
	var trainer *Trainer
	if _, err := trainer.Train(context.Background()); !errors.Is(err, errs.ErrInvalidArgument) {
		t.Fatalf("nil trainer: %v", err)
	}
}

func TestTrainNilContext(t *testing.T) {
	cfg, _ := NewConfig(2, 0.01)
	step := func(ctx context.Context, epoch int, batchIndex int64) (float64, error) { return 0.5, nil }
	trainer, err := NewTrainer(cfg, step, nil, 1)
	if err != nil {
		t.Fatalf("NewTrainer: %v", err)
	}
	//lint:ignore SA1012 nil context is the behavior under test (must be rejected)
	if _, err := trainer.Train(nil); !errors.Is(err, context.Canceled) {
		t.Fatalf("nil context: %v", err)
	}
}

func TestConfigValidate(t *testing.T) {
	// Nil config.
	if err := (*Config)(nil).Validate(); !errors.Is(err, errs.ErrInvalidArgument) {
		t.Fatalf("nil config validate: %v", err)
	}

	// Zero epochs.
	if err := (&Config{Epochs: 0, LearningRate: 0.01}).Validate(); !errors.Is(err, errs.ErrInvalidArgument) {
		t.Fatalf("zero epochs validate accepted: %v", err)
	}

	// Zero learning rate.
	if err := (&Config{Epochs: 3, LearningRate: 0}).Validate(); !errors.Is(err, errs.ErrInvalidArgument) {
		t.Fatalf("zero learning rate validate accepted: %v", err)
	}

	// Valid.
	if err := (&Config{Epochs: 3, LearningRate: 0.01}).Validate(); err != nil {
		t.Fatalf("valid config validate: %v", err)
	}
}

func TestNewConfigDefaults(t *testing.T) {
	cfg, err := NewConfig(5, 0.001)
	if err != nil {
		t.Fatalf("NewConfig: %v", err)
	}
	if cfg.Epochs != 5 {
		t.Fatalf("Epochs = %d, want 5", cfg.Epochs)
	}
	if cfg.LearningRate != 0.001 {
		t.Fatalf("LearningRate = %g, want 0.001", cfg.LearningRate)
	}
	if cfg.Seed != 42 {
		t.Fatalf("Seed = %d, want 42", cfg.Seed)
	}
}

func TestEpochResultDuration(t *testing.T) {
	cfg, err := NewConfig(1, 0.01)
	if err != nil {
		t.Fatalf("NewConfig: %v", err)
	}
	step := func(ctx context.Context, epoch int, batchIndex int64) (float64, error) {
		time.Sleep(time.Millisecond)
		return 0.5, nil
	}
	cb := &countingCallback{}
	trainer, err := NewTrainer(cfg, step, cb, 1)
	if err != nil {
		t.Fatalf("NewTrainer: %v", err)
	}

	result, err := trainer.Train(context.Background())
	if err != nil {
		t.Fatalf("Train: %v", err)
	}
	if len(result.EpochResults) != 1 {
		t.Fatalf("len(EpochResults) = %d, want 1", len(result.EpochResults))
	}
	if result.EpochResults[0].Duration <= 0 {
		t.Fatal("EpochResults[0].Duration should be positive")
	}
	if result.Duration <= 0 {
		t.Fatal("TrainResult.Duration should be positive")
	}
}

func TestMultiCallback(t *testing.T) {
	cb1 := &countingCallback{}
	cb2 := &countingCallback{}
	multi := MultiCallback{cb1, cb2}

	cfg, _ := NewConfig(1, 0.01)
	step := func(ctx context.Context, epoch int, batchIndex int64) (float64, error) { return 0.5, nil }
	trainer, err := NewTrainer(cfg, step, multi, 1)
	if err != nil {
		t.Fatalf("NewTrainer: %v", err)
	}

	if _, err := trainer.Train(context.Background()); err != nil {
		t.Fatalf("Train: %v", err)
	}

	_, _, _, _, bs1, be1 := cb1.snapshot()
	_, _, _, _, bs2, be2 := cb2.snapshot()
	if len(bs1) != 1 {
		t.Fatalf("cb1 batchStart = %d, want 1", len(bs1))
	}
	if len(bs2) != 1 {
		t.Fatalf("cb2 batchStart = %d, want 1", len(bs2))
	}
	if len(be1) != 1 {
		t.Fatalf("cb1 batchEnd = %d, want 1", len(be1))
	}
	if len(be2) != 1 {
		t.Fatalf("cb2 batchEnd = %d, want 1", len(be2))
	}
}

func TestCallbackFunc(t *testing.T) {
	called := false
	cb := CallbackFunc(func(ctx context.Context, hook string, args ...any) error {
		called = true
		return nil
	})
	cfg, _ := NewConfig(1, 0.01)
	step := func(ctx context.Context, epoch int, batchIndex int64) (float64, error) { return 0.5, nil }
	trainer, err := NewTrainer(cfg, step, cb, 1)
	if err != nil {
		t.Fatalf("NewTrainer: %v", err)
	}
	if _, err := trainer.Train(context.Background()); err != nil {
		t.Fatalf("Train: %v", err)
	}
	if !called {
		t.Fatal("CallbackFunc was not called")
	}
}

func TestTrainResultErrorPropagation(t *testing.T) {
	cfg, err := NewConfig(2, 0.01)
	if err != nil {
		t.Fatalf("NewConfig: %v", err)
	}
	stepErr := errors.New("step failed")
	step := func(ctx context.Context, epoch int, batchIndex int64) (float64, error) {
		return 0, stepErr
	}
	cb := &countingCallback{}
	trainer, err := NewTrainer(cfg, step, cb, 1)
	if err != nil {
		t.Fatalf("NewTrainer: %v", err)
	}

	result, err := trainer.Train(context.Background())
	if err == nil {
		t.Fatal("expected step error")
	}
	if !errors.Is(err, stepErr) {
		t.Fatalf("expected %v, got %v", stepErr, err)
	}
	if result.Error != stepErr {
		t.Fatalf("result.Error = %v, want %v", result.Error, stepErr)
	}
	if result.EpochsCompleted != 0 {
		t.Fatalf("EpochsCompleted = %d, want 0", result.EpochsCompleted)
	}
}
