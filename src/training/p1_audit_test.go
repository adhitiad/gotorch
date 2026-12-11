package training

import (
	"context"
	"errors"
	"testing"

	"github.com/adhitiad/gotorch/src/autograd"
	"github.com/adhitiad/gotorch/src/errs"
	"github.com/adhitiad/gotorch/src/nn"
	"github.com/adhitiad/gotorch/src/optim"
	"github.com/adhitiad/gotorch/src/tensor"
)

func TestGradientClipperNilAndDisabled(t *testing.T) {
	clipper := NewGradientClipper(0)
	norm, scale, err := clipper.Clip(nil, nil)
	if err != nil || norm != 0 || scale != 1 {
		t.Fatalf("disabled clipper: norm=%g scale=%g err=%v", norm, scale, err)
	}

	clipper = NewGradientClipper(-1)
	norm, scale, err = clipper.Clip(nil, nil)
	if err != nil || norm != 0 || scale != 1 {
		t.Fatalf("negative clipper: norm=%g scale=%g err=%v", norm, scale, err)
	}
}

func TestOptimizerTrainerRunValidation(t *testing.T) {
	tape := autograd.NewTape()
	defer tape.Close()

	val, err := tensor.From[float64]([]float64{1, 2}, 2)
	if err != nil {
		t.Fatalf("tensor.From: %v", err)
	}
	param, err := nn.NewParameter("w", val, true)
	if err != nil {
		val.Close()
		t.Fatalf("NewParameter: %v", err)
	}
	val.Close()
	params := []optim.Param{{Name: "w", Parameter: param}}
	opt, err := optim.NewSGD(optim.SGDConfig{LearningRate: 0.01})
	if err != nil {
		t.Fatalf("NewSGD: %v", err)
	}
	defer opt.Close()

	step := func(context.Context, int, int64) (float64, error) { return 0.1, nil }
	trainer, err := NewOptimizerTrainer(1, 1, opt, params, 0, nil, step, nil, tape)
	if err != nil {
		t.Fatalf("NewOptimizerTrainer: %v", err)
	}

	//lint:ignore SA1012 nil context is the behavior under test (must be rejected)
	if _, err := trainer.Run(nil); !errors.Is(err, context.Canceled) {
		t.Fatalf("nil ctx: %v", err)
	}

	var nilTrainer *OptimizerTrainer
	if _, err := nilTrainer.Run(context.Background()); !errors.Is(err, errs.ErrInvalidArgument) {
		t.Fatalf("nil trainer: %v", err)
	}
}

func TestTrainLoopAndEvalLoopNilReceiver(t *testing.T) {
	var tl *TrainLoop
	if _, err := tl.Run(context.Background()); !errors.Is(err, errs.ErrInvalidArgument) {
		t.Fatalf("TrainLoop nil: %v", err)
	}
	var el *EvalLoop
	if _, err := el.Run(context.Background()); !errors.Is(err, errs.ErrInvalidArgument) {
		t.Fatalf("EvalLoop nil: %v", err)
	}
}
