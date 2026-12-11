package training

import (
	"context"
	"errors"
	"math"
	"testing"

	"github.com/adhitiad/gotorch/src/optim"
	"github.com/adhitiad/gotorch/src/tensor"
)

func TestOptimizerTrainerLossScalerSkipsNonFinite(t *testing.T) {
	tape, _, param := policyRig(t, []float64{0, 0})
	optimizer, err := optim.NewSGD(optim.SGDConfig{LearningRate: 1})
	if err != nil {
		t.Fatalf("NewSGD: %v", err)
	}
	defer optimizer.Close()
	scaler, err := NewLossScaler(2, 100)
	if err != nil {
		t.Fatalf("NewLossScaler: %v", err)
	}

	step := func(ctx context.Context, epoch int, batchIndex int64) (float64, error) {
		nnCtx := NNContextFromContext(ctx)
		if nnCtx == nil {
			return 0, errors.New("nn context tidak tersedia")
		}
		variable, err := nnCtx.Variable(param)
		if err != nil {
			return 0, err
		}
		grad := []float64{2, 0}
		if batchIndex == 0 {
			grad = []float64{math.Inf(1), 0}
		}
		gradTensor, err := tensor.From[float64](grad, 2)
		if err != nil {
			return 0, err
		}
		if err := variable.SetGrad(gradTensor); err != nil {
			gradTensor.Close()
			return 0, err
		}
		return 0.5, nil
	}
	trainer, err := NewOptimizerTrainer(1, 2, optimizer,
		[]optim.Param{{Name: "w", Parameter: param}}, 0, nil, step, nil, tape,
		WithLossScaler(scaler))
	if err != nil {
		t.Fatalf("NewOptimizerTrainer: %v", err)
	}
	if _, err := trainer.Run(context.Background()); err != nil {
		t.Fatalf("Run: %v", err)
	}
	// Batch pertama (Inf) dilewati; batch kedua melangkah penuh karena
	// skala sudah dikecilkan ke 1 oleh backoff.
	assertPolicyValues(t, "parameter setelah skip", readPolicyParam(t, param), []float64{-2, 0})
	if scaler.Scale() != 1 {
		t.Fatalf("skala setelah backoff = %g, want 1", scaler.Scale())
	}
}

func TestOptimizerTrainerClipValueOption(t *testing.T) {
	tape, _, param := policyRig(t, []float64{0, 0})
	optimizer, err := optim.NewSGD(optim.SGDConfig{LearningRate: 1})
	if err != nil {
		t.Fatalf("NewSGD: %v", err)
	}
	defer optimizer.Close()

	step := gradInjectionStep(param, [][]float64{{10, 0}})
	trainer, err := NewOptimizerTrainer(1, 1, optimizer,
		[]optim.Param{{Name: "w", Parameter: param}}, 0, nil, step, nil, tape,
		WithGradientClipValue(2))
	if err != nil {
		t.Fatalf("NewOptimizerTrainer: %v", err)
	}
	if _, err := trainer.Run(context.Background()); err != nil {
		t.Fatalf("Run: %v", err)
	}
	assertPolicyValues(t, "parameter setelah clip nilai", readPolicyParam(t, param), []float64{-2, 0})
}

func TestNNContextFromContextMissing(t *testing.T) {
	if got := NNContextFromContext(context.Background()); got != nil {
		t.Fatalf("NNContextFromContext polos = %v, want nil", got)
	}
	//lint:ignore SA1012 nil context is the behavior under test (must be rejected)
	if got := NNContextFromContext(nil); got != nil {
		t.Fatalf("NNContextFromContext nil = %v, want nil", got)
	}
}
