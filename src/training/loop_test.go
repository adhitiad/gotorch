package training

import (
	"context"
	"errors"
	"testing"

	"github.com/adhitiad/gotorch/src/errs"
)

// TestEvalLoopRun menguji loop evaluasi dasar.
func TestEvalLoopRun(t *testing.T) {
	loop, err := NewEvalLoop(3, func(ctx context.Context, batchIndex int64) (float64, error) {
		return float64(batchIndex + 1), nil
	}, nil)
	if err != nil {
		t.Fatalf("NewEvalLoop: %v", err)
	}

	result, err := loop.Run(context.Background())
	if err != nil {
		t.Fatalf("Run: %v", err)
	}
	// Loss = (1 + 2 + 3) / 3 = 2.0
	if result.Loss != 2.0 {
		t.Fatalf("Loss = %g, want 2.0", result.Loss)
	}
	if result.BatchCount != 3 {
		t.Fatalf("BatchCount = %d, want 3", result.BatchCount)
	}
	if result.Duration < 0 {
		t.Fatal("Duration should not be negative")
	}
	if result.Metrics["loss"] != 2.0 {
		t.Fatalf("Metrics[loss] = %g, want 2.0", result.Metrics["loss"])
	}
}

// TestEvalLoopNilContext menguji konteks nol.
func TestEvalLoopNilContext(t *testing.T) {
	loop, _ := NewEvalLoop(1, func(ctx context.Context, batchIndex int64) (float64, error) {
		return 0.5, nil
	}, nil)
	//lint:ignore SA1012 nil context is the behavior under test (must be rejected)
	if _, err := loop.Run(nil); err == nil {
		t.Fatal("nil context should be rejected")
	}
}

// TestEvalLoopStepError menguji error dari step evaluasi.
func TestEvalLoopStepError(t *testing.T) {
	stepErr := errors.New("step failed")
	loop, err := NewEvalLoop(2, func(ctx context.Context, batchIndex int64) (float64, error) {
		if batchIndex == 1 {
			return 0, stepErr
		}
		return 0.5, nil
	}, nil)
	if err != nil {
		t.Fatalf("NewEvalLoop: %v", err)
	}

	result, err := loop.Run(context.Background())
	if err == nil {
		t.Fatal("expected step error")
	}
	if !errors.Is(err, stepErr) {
		t.Fatalf("expected %v, got %v", stepErr, err)
	}
	if result.Error != stepErr {
		t.Fatalf("result.Error = %v, want %v", result.Error, stepErr)
	}
}

// TestTrainLoopRun menguji loop pelatihan dasar.
func TestTrainLoopRun(t *testing.T) {
	loop, err := NewTrainLoop(2, 2, func(ctx context.Context, epoch int, batchIndex int64) (float64, error) {
		return float64(epoch) + 0.1*float64(batchIndex), nil
	}, nil, nil)
	if err != nil {
		t.Fatalf("NewTrainLoop: %v", err)
	}

	result, err := loop.Run(context.Background())
	if err != nil {
		t.Fatalf("Run: %v", err)
	}
	if result.EpochsCompleted != 2 {
		t.Fatalf("EpochsCompleted = %d, want 2", result.EpochsCompleted)
	}
	// Epoch 1: (1.0 + 1.1) / 2 = 1.05
	// Epoch 2: (2.0 + 2.1) / 2 = 2.05
	if result.EpochResults[0].Loss != 1.05 {
		t.Fatalf("Epoch 1 Loss = %g, want 1.05", result.EpochResults[0].Loss)
	}
	if result.EpochResults[1].Loss != 2.05 {
		t.Fatalf("Epoch 2 Loss = %g, want 2.05", result.EpochResults[1].Loss)
	}
	if result.FinalLoss != 2.05 {
		t.Fatalf("FinalLoss = %g, want 2.05", result.FinalLoss)
	}
}

// TestTrainLoopContextCancellation menguji pembatalan konteks.
func TestTrainLoopContextCancellation(t *testing.T) {
	loop, err := NewTrainLoop(5, 2, func(ctx context.Context, epoch int, batchIndex int64) (float64, error) {
		return 0.5, nil
	}, nil, nil)
	if err != nil {
		t.Fatalf("NewTrainLoop: %v", err)
	}

	ctx, cancel := context.WithCancel(context.Background())
	cancel()

	result, err := loop.Run(ctx)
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

// TestTrainLoopMetrics menguji pelacakan metrik.
func TestTrainLoopMetrics(t *testing.T) {
	metrics := NewMetricSet(NewLossMetric())
	loop, err := NewTrainLoop(1, 2, func(ctx context.Context, epoch int, batchIndex int64) (float64, error) {
		return 1.0, nil
	}, metrics, nil)
	if err != nil {
		t.Fatalf("NewTrainLoop: %v", err)
	}

	if _, err := loop.Run(context.Background()); err != nil {
		t.Fatalf("Run: %v", err)
	}
	if v := metrics.Value("loss"); v != 1.0 {
		t.Fatalf("metrics loss = %g, want 1.0", v)
	}
}

// TestNewTrainLoopValidation menguji validasi konstruktor.
func TestNewTrainLoopValidation(t *testing.T) {
	if _, err := NewTrainLoop(0, 1, nil, nil, nil); !errors.Is(err, errs.ErrInvalidArgument) {
		t.Fatalf("zero epochs: %v", err)
	}
	if _, err := NewTrainLoop(3, 0, nil, nil, nil); !errors.Is(err, errs.ErrInvalidArgument) {
		t.Fatalf("zero numBatches: %v", err)
	}
	if _, err := NewTrainLoop(3, 1, nil, nil, nil); !errors.Is(err, errs.ErrInvalidArgument) {
		t.Fatalf("nil step: %v", err)
	}
}

// TestNewEvalLoopValidation menguji validasi konstruktor EvalLoop.
func TestNewEvalLoopValidation(t *testing.T) {
	if _, err := NewEvalLoop(0, nil, nil); !errors.Is(err, errs.ErrInvalidArgument) {
		t.Fatalf("zero numBatches: %v", err)
	}
	if _, err := NewEvalLoop(1, nil, nil); !errors.Is(err, errs.ErrInvalidArgument) {
		t.Fatalf("nil step: %v", err)
	}
}
