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

func TestTrainerClosePreventsRun(t *testing.T) {
	step := func(ctx context.Context, epoch int, batchIndex int64) (float64, error) {
		return 1.0, nil
	}
	trainer := newLifecycleTrainer(t, 1, 1, step, nil)

	if err := trainer.Close(); err != nil {
		t.Fatalf("Close: %v", err)
	}
	if trainer.State() != StateClosed {
		t.Fatalf("State = %s, want closed", trainer.State())
	}
	if _, err := trainer.Train(context.Background()); !errors.Is(err, errs.ErrInvalidState) {
		t.Fatalf("Train setelah Close: %v, want ErrInvalidState", err)
	}
	if err := trainer.Close(); err != nil {
		t.Fatalf("Close kedua harus idempoten: %v", err)
	}
	if err := trainer.Reset(); !errors.Is(err, errs.ErrInvalidState) {
		t.Fatalf("Reset setelah Close: %v, want ErrInvalidState", err)
	}
}

func TestTrainerConcurrentRunRejected(t *testing.T) {
	started := make(chan struct{})
	release := make(chan struct{})
	step := func(ctx context.Context, epoch int, batchIndex int64) (float64, error) {
		close(started)
		<-release
		return 1.0, nil
	}
	trainer := newLifecycleTrainer(t, 1, 1, step, nil)

	done := make(chan error, 1)
	go func() {
		_, err := trainer.Train(context.Background())
		done <- err
	}()

	<-started
	if _, err := trainer.Train(context.Background()); !errors.Is(err, errs.ErrInvalidState) {
		t.Fatalf("Train kedua saat aktif: %v, want ErrInvalidState", err)
	}
	if err := trainer.Reset(); !errors.Is(err, errs.ErrInvalidState) {
		t.Fatalf("Reset saat aktif: %v, want ErrInvalidState", err)
	}
	if err := trainer.Close(); !errors.Is(err, errs.ErrInvalidState) {
		t.Fatalf("Close saat aktif: %v, want ErrInvalidState", err)
	}

	close(release)
	if err := <-done; err != nil {
		t.Fatalf("Train pertama: %v", err)
	}
	if trainer.State() != StateCompleted {
		t.Fatalf("State = %s, want completed", trainer.State())
	}
}

func TestTrainLoopLifecycleModuleMode(t *testing.T) {
	module := &lifecycleFakeModule{}
	var modes []bool
	step := func(ctx context.Context, epoch int, batchIndex int64) (float64, error) {
		modes = append(modes, module.IsTraining())
		return 0.5, nil
	}
	loop, err := NewTrainLoop(2, 2, step, nil, nil, WithTrainModule(module))
	if err != nil {
		t.Fatalf("NewTrainLoop: %v", err)
	}

	if _, err := loop.Run(context.Background()); err != nil {
		t.Fatalf("Run: %v", err)
	}
	if len(modes) != 4 {
		t.Fatalf("langkah terpanggil %d kali, want 4", len(modes))
	}
	for i, mode := range modes {
		if !mode {
			t.Errorf("langkah %d berjalan dalam mode eval, want train", i)
		}
	}
	if module.IsTraining() {
		t.Fatal("mode modul harus pulih ke false setelah Run")
	}
	if loop.State() != StateCompleted {
		t.Fatalf("State = %s, want completed", loop.State())
	}
	if progress := loop.Progress(); progress.Step != 4 || progress.EpochsCompleted != 2 {
		t.Fatalf("Progress = %+v", progress)
	}
}

func TestEvalLoopLifecycleDeterministic(t *testing.T) {
	module := &lifecycleFakeModule{}
	module.Train(true)

	calls := 0
	var modes []bool
	step := func(ctx context.Context, batchIndex int64) (float64, error) {
		calls++
		modes = append(modes, module.IsTraining())
		if module.IsTraining() {
			return float64(calls), nil
		}
		return 1.0, nil
	}
	loop, err := NewEvalLoop(3, step, nil, WithEvalModule(module))
	if err != nil {
		t.Fatalf("NewEvalLoop: %v", err)
	}

	first, err := loop.Run(context.Background())
	if err != nil {
		t.Fatalf("Run pertama: %v", err)
	}
	if first.Loss != 1.0 {
		t.Fatalf("loss run pertama = %g, want 1.0 (deterministik dalam mode eval)", first.Loss)
	}
	if !module.IsTraining() {
		t.Fatal("mode modul harus pulih ke true setelah Run")
	}
	if loop.State() != StateCompleted {
		t.Fatalf("State = %s, want completed", loop.State())
	}
	if progress := loop.Progress(); progress.Step != 3 || progress.Epoch != 0 {
		t.Fatalf("Progress = %+v", progress)
	}

	second, err := loop.Run(context.Background())
	if err != nil {
		t.Fatalf("Run kedua: %v", err)
	}
	if second.Loss != first.Loss {
		t.Fatalf("loss run kedua = %g, want identik dengan run pertama %g", second.Loss, first.Loss)
	}
	for i, mode := range modes {
		if mode {
			t.Errorf("langkah evaluasi %d berjalan dalam mode train, want eval", i)
		}
	}
}

func TestOptimizerTrainerLifecycle(t *testing.T) {
	tape := autograd.NewTape()
	defer tape.Close()

	value, err := tensor.From[float64]([]float64{1, 2}, 2)
	if err != nil {
		t.Fatalf("tensor.From: %v", err)
	}
	param, err := nn.NewParameter("w", value, true)
	if err != nil {
		value.Close()
		t.Fatalf("NewParameter: %v", err)
	}
	value.Close()
	params := []optim.Param{{Name: "w", Parameter: param}}

	optimizer, err := optim.NewSGD(optim.SGDConfig{LearningRate: 0.01})
	if err != nil {
		t.Fatalf("NewSGD: %v", err)
	}
	defer optimizer.Close()

	step := func(ctx context.Context, epoch int, batchIndex int64) (float64, error) {
		return 0.1, nil
	}
	trainer, err := NewOptimizerTrainer(2, 2, optimizer, params, 0, nil, step, nil, tape)
	if err != nil {
		t.Fatalf("NewOptimizerTrainer: %v", err)
	}

	if _, err := trainer.Run(context.Background()); err != nil {
		t.Fatalf("Run: %v", err)
	}
	if trainer.State() != StateCompleted {
		t.Fatalf("State = %s, want completed", trainer.State())
	}
	if progress := trainer.Progress(); progress.Step != 4 || progress.EpochsCompleted != 2 {
		t.Fatalf("Progress = %+v", progress)
	}
}

func TestLifecycleNilReceivers(t *testing.T) {
	var trainer *Trainer
	if trainer.State() != StateInitialized {
		t.Fatalf("Trainer nil State = %s, want initialized", trainer.State())
	}
	if trainer.Progress().State != StateInitialized {
		t.Fatalf("Trainer nil Progress.State = %s, want initialized", trainer.Progress().State)
	}
	if err := trainer.Reset(); !errors.Is(err, errs.ErrInvalidArgument) {
		t.Fatalf("Trainer nil Reset: %v, want ErrInvalidArgument", err)
	}
	if err := trainer.Close(); !errors.Is(err, errs.ErrInvalidArgument) {
		t.Fatalf("Trainer nil Close: %v, want ErrInvalidArgument", err)
	}

	var trainLoop *TrainLoop
	if trainLoop.State() != StateInitialized {
		t.Fatalf("TrainLoop nil State = %s, want initialized", trainLoop.State())
	}
	var evalLoop *EvalLoop
	if evalLoop.State() != StateInitialized {
		t.Fatalf("EvalLoop nil State = %s, want initialized", evalLoop.State())
	}
	var optTrainer *OptimizerTrainer
	if optTrainer.State() != StateInitialized {
		t.Fatalf("OptimizerTrainer nil State = %s, want initialized", optTrainer.State())
	}
}
