package training

import (
	"context"
	"errors"
	"math"
	"testing"

	"github.com/adhitiad/gotorch/src/errs"
	"github.com/adhitiad/gotorch/src/optim"
)

func TestRecipeConfigValidation(t *testing.T) {
	if err := DefaultRecipeConfig().Validate(); err != nil {
		t.Fatalf("default config harus valid: %v", err)
	}

	cases := []struct {
		name   string
		mutate func(*RecipeConfig)
	}{
		{"epochs nol", func(c *RecipeConfig) { c.Epochs = 0 }},
		{"lr nol", func(c *RecipeConfig) { c.LearningRate = 0 }},
		{"lr NaN", func(c *RecipeConfig) { c.LearningRate = math.NaN() }},
		{"batch nol", func(c *RecipeConfig) { c.BatchSize = 0 }},
		{"optimizer tak dikenal", func(c *RecipeConfig) { c.Optimizer = "rmsprop" }},
		{"momentum di luar rentang", func(c *RecipeConfig) { c.Optimizer = "sgd"; c.Momentum = 1 }},
		{"beta di luar rentang", func(c *RecipeConfig) { c.Beta1 = 1.5 }},
		{"scheduler tak dikenal", func(c *RecipeConfig) { c.Scheduler = "cyclic" }},
		{"exponential tanpa gamma", func(c *RecipeConfig) { c.Scheduler = "exponential" }},
		{"steplr tanpa step size", func(c *RecipeConfig) { c.Scheduler = "steplr"; c.Gamma = 0.5 }},
		{"cosine minimum melebihi lr", func(c *RecipeConfig) { c.Scheduler = "cosine"; c.TotalSteps = 10; c.MinimumLR = 1 }},
		{"akumulasi nol", func(c *RecipeConfig) { c.GradientAccumulationSteps = 0 }},
		{"loss scale negatif", func(c *RecipeConfig) { c.LossScale = -2 }},
		{"early stopping tanpa arah", func(c *RecipeConfig) {
			c.EarlyStopping = &EarlyStoppingPolicy{Metric: "loss", Patience: 2}
		}},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			cfg := DefaultRecipeConfig()
			tc.mutate(&cfg)
			if err := cfg.Validate(); !errors.Is(err, errs.ErrInvalidArgument) {
				t.Fatalf("Validate: %v, want ErrInvalidArgument", err)
			}
		})
	}
}

func TestRecipeBuilders(t *testing.T) {
	base := DefaultRecipeConfig()

	sgdCfg := base
	sgdCfg.Optimizer = "sgd"
	sgdCfg.Momentum = 0.9
	sgdOpt, err := sgdCfg.BuildOptimizer()
	if err != nil {
		t.Fatalf("BuildOptimizer sgd: %v", err)
	}
	if sgdOpt.Name() != "sgd" {
		t.Fatalf("Name sgd = %q", sgdOpt.Name())
	}

	adamCfg := base
	adamCfg.Optimizer = "adam"
	adamOpt, err := adamCfg.BuildOptimizer()
	if err != nil {
		t.Fatalf("BuildOptimizer adam: %v", err)
	}
	if adamOpt.Name() != "adam" {
		t.Fatalf("Name adam = %q", adamOpt.Name())
	}

	adamwCfg := base
	adamwCfg.Optimizer = "adamw"
	adamwOpt, err := adamwCfg.BuildOptimizer()
	if err != nil {
		t.Fatalf("BuildOptimizer adamw: %v", err)
	}
	if adamwOpt.Name() != "adamw" {
		t.Fatalf("Name adamw = %q", adamwOpt.Name())
	}

	expCfg := base
	expCfg.Scheduler = "exponential"
	expCfg.Gamma = 0.5
	expCfg.LearningRate = 0.1
	sched, err := expCfg.BuildScheduler()
	if err != nil {
		t.Fatalf("BuildScheduler exponential: %v", err)
	}
	if _, ok := sched.(optim.StatefulScheduler); !ok {
		t.Fatal("scheduler resep harus StatefulScheduler")
	}
	recorder := &schedulerRecorder{}
	for i := 0; i < 2; i++ {
		if err := sched.Step(recorder); err != nil {
			t.Fatalf("Step scheduler: %v", err)
		}
	}
	if recorder.rate != 0.025 {
		t.Fatalf("LR setelah 2 langkah eksponensial = %g, want 0.025", recorder.rate)
	}

	unknown := base
	unknown.Optimizer = "nope"
	if _, err := unknown.BuildOptimizer(); !errors.Is(err, errs.ErrInvalidArgument) {
		t.Fatalf("optimizer tak dikenal: %v, want ErrInvalidArgument", err)
	}
	unknown.Scheduler = "nope"
	if _, err := unknown.BuildScheduler(); !errors.Is(err, errs.ErrInvalidArgument) {
		t.Fatalf("scheduler tak dikenal: %v, want ErrInvalidArgument", err)
	}
}

func TestEarlyStoppingPolicyLogic(t *testing.T) {
	minPolicy := EarlyStoppingPolicy{Metric: "loss", Direction: MetricMinimize, Patience: 2, MinDelta: 0.05}
	stopper := newEarlyStopper(minPolicy)

	steps := []struct {
		value    float64
		improved bool
		stop     bool
	}{
		{1.0, true, false},
		{0.9, true, false},
		{0.94, false, false},
		{0.93, false, true},
	}
	for i, step := range steps {
		improved, stop := stopper.observe(step.value)
		if improved != step.improved || stop != step.stop {
			t.Fatalf("minimize observasi %d (%g): improved=%v stop=%v, want %v/%v", i, step.value, improved, stop, step.improved, step.stop)
		}
	}

	maxPolicy := EarlyStoppingPolicy{Metric: "acc", Direction: MetricMaximize, Patience: 1}
	maxStopper := newEarlyStopper(maxPolicy)
	if improved, stop := maxStopper.observe(0.5); !improved || stop {
		t.Fatalf("maximize pertama: improved=%v stop=%v", improved, stop)
	}
	if improved, stop := maxStopper.observe(0.4); improved || !stop {
		t.Fatalf("maximize memburuk dengan patience 1: improved=%v stop=%v, want false/true", improved, stop)
	}

	nanStopper := newEarlyStopper(maxPolicy)
	if improved, stop := nanStopper.observe(math.NaN()); improved || stop {
		t.Fatalf("NaN pertama: improved=%v stop=%v, want false/false", improved, stop)
	}
	if improved, _ := nanStopper.observe(0.5); !improved {
		t.Fatal("nilai finite pertama setelah NaN harus membaik")
	}
}

func TestTrainerRequestStopGraceful(t *testing.T) {
	config, err := NewConfig(5, 0.01)
	if err != nil {
		t.Fatalf("NewConfig: %v", err)
	}
	var trainer *Trainer
	stopOnce := true
	callback := CallbackFunc(func(ctx context.Context, hook string, args ...any) error {
		if hook == "OnEpochEnd" && stopOnce {
			stopOnce = false
			trainer.RequestStop()
		}
		return nil
	})
	step := func(ctx context.Context, epoch int, batchIndex int64) (float64, error) {
		return 1.0, nil
	}
	trainer, err = NewTrainer(config, step, callback, 2)
	if err != nil {
		t.Fatalf("NewTrainer: %v", err)
	}

	result, err := trainer.Train(context.Background())
	if err != nil {
		t.Fatalf("Train dengan request stop: %v", err)
	}
	if result.EpochsCompleted != 1 {
		t.Fatalf("EpochsCompleted = %d, want 1 (berhenti setelah epok pertama)", result.EpochsCompleted)
	}
	if trainer.State() != StateCompleted {
		t.Fatalf("State = %s, want completed (stop anggun bukan error)", trainer.State())
	}
	if !trainer.Progress().StopRequested {
		t.Fatal("Progress.StopRequested harus true setelah RequestStop")
	}

	// Run berikutnya mereset flag stop dan berjalan penuh.
	result, err = trainer.Train(context.Background())
	if err != nil {
		t.Fatalf("Train kedua: %v", err)
	}
	if result.EpochsCompleted != 5 {
		t.Fatalf("EpochsCompleted run kedua = %d, want 5", result.EpochsCompleted)
	}
}
