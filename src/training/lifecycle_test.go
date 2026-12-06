package training

import (
	"context"
	"errors"
	"sync"
	"testing"

	"github.com/adhitiad/gotorch/src/autograd"
	"github.com/adhitiad/gotorch/src/errs"
	"github.com/adhitiad/gotorch/src/nn"
	"github.com/adhitiad/gotorch/src/optim"
	"github.com/adhitiad/gotorch/src/tensor"
)

// lifecycleFakeModule adalah nn.Module palsu yang hanya merekam mode
// train/eval untuk pengujian integrasi mode pada loop.
type lifecycleFakeModule struct {
	mu       sync.Mutex
	training bool
}

func (m *lifecycleFakeModule) Name() string { return "lifecycle-fake" }

func (m *lifecycleFakeModule) Parameters() []nn.NamedParameter { return nil }

func (m *lifecycleFakeModule) Buffers() []nn.NamedBuffer { return nil }

func (m *lifecycleFakeModule) Train(enabled bool) {
	m.mu.Lock()
	defer m.mu.Unlock()
	m.training = enabled
}

func (m *lifecycleFakeModule) IsTraining() bool {
	m.mu.Lock()
	defer m.mu.Unlock()
	return m.training
}

func (m *lifecycleFakeModule) Close() error { return nil }

func newLifecycleTrainer(t *testing.T, epochs int, batches int64, step TrainStep, callback Callback) *Trainer {
	t.Helper()
	config, err := NewConfig(epochs, 0.01)
	if err != nil {
		t.Fatalf("NewConfig: %v", err)
	}
	trainer, err := NewTrainer(config, step, callback, batches)
	if err != nil {
		t.Fatalf("NewTrainer: %v", err)
	}
	return trainer
}

func TestCanTransitionTable(t *testing.T) {
	allowed := [][2]TrainerState{
		{StateInitialized, StateTraining},
		{StateInitialized, StateEvaluating},
		{StateInitialized, StateCheckpointing},
		{StateInitialized, StateCancelled},
		{StateInitialized, StateClosed},
		{StateTraining, StateEvaluating},
		{StateTraining, StateCheckpointing},
		{StateTraining, StateCompleted},
		{StateTraining, StateCancelled},
		{StateTraining, StateFailed},
		{StateEvaluating, StateTraining},
		{StateEvaluating, StateCheckpointing},
		{StateCheckpointing, StateEvaluating},
		{StateCheckpointing, StateCompleted},
		{StateCompleted, StateTraining},
		{StateCompleted, StateEvaluating},
		{StateCompleted, StateCheckpointing},
		{StateCompleted, StateClosed},
		{StateCancelled, StateTraining},
		{StateCancelled, StateClosed},
		{StateFailed, StateTraining},
		{StateFailed, StateClosed},
	}
	for _, pair := range allowed {
		if !CanTransition(pair[0], pair[1]) {
			t.Errorf("CanTransition(%s, %s) = false, want true", pair[0], pair[1])
		}
	}

	forbidden := [][2]TrainerState{
		{StateInitialized, StateInitialized},
		{StateInitialized, StateCompleted},
		{StateInitialized, StateFailed},
		{StateTraining, StateInitialized},
		{StateTraining, StateTraining},
		{StateTraining, StateClosed},
		{StateEvaluating, StateClosed},
		{StateCheckpointing, StateClosed},
		{StateCompleted, StateCompleted},
		{StateCompleted, StateCancelled},
		{StateCompleted, StateFailed},
		{StateFailed, StateFailed},
		{StateClosed, StateTraining},
		{StateClosed, StateClosed},
	}
	for _, pair := range forbidden {
		if CanTransition(pair[0], pair[1]) {
			t.Errorf("CanTransition(%s, %s) = true, want false", pair[0], pair[1])
		}
	}

	if CanTransition(TrainerState(99), StateTraining) {
		t.Error("CanTransition dari status tak dikenal harus false")
	}
	if got := TrainerState(99).String(); got != "unknown" {
		t.Errorf("String status tak dikenal = %q, want unknown", got)
	}
}

func TestLifecycleMachineTransitions(t *testing.T) {
	lc := newLifecycle()

	if err := lc.begin(StateTraining, 2, 3); err != nil {
		t.Fatalf("begin training: %v", err)
	}
	snap := lc.Snapshot()
	if snap.State != StateTraining || snap.EpochsTotal != 2 || snap.BatchesPerEpoch != 3 {
		t.Fatalf("snapshot setelah begin = %+v", snap)
	}

	if err := lc.begin(StateTraining, 2, 3); !errors.Is(err, errs.ErrInvalidState) {
		t.Fatalf("begin kedua saat aktif: %v, want ErrInvalidState", err)
	}
	if err := lc.reset(); !errors.Is(err, errs.ErrInvalidState) {
		t.Fatalf("reset saat aktif: %v, want ErrInvalidState", err)
	}
	if err := lc.close(); !errors.Is(err, errs.ErrInvalidState) {
		t.Fatalf("close saat aktif: %v, want ErrInvalidState", err)
	}

	if err := lc.beginCheckpointing(); err != nil {
		t.Fatalf("beginCheckpointing: %v", err)
	}
	if err := lc.endCheckpointing(StateTraining); err != nil {
		t.Fatalf("endCheckpointing ke training: %v", err)
	}
	if err := lc.transition(StateEvaluating); err != nil {
		t.Fatalf("training -> evaluating: %v", err)
	}
	if err := lc.beginCheckpointing(); err != nil {
		t.Fatalf("beginCheckpointing dari evaluating: %v", err)
	}
	if err := lc.endCheckpointing(StateEvaluating); err != nil {
		t.Fatalf("endCheckpointing ke evaluating: %v", err)
	}

	lc.finish(context.Background(), nil)
	if lc.State() != StateCompleted {
		t.Fatalf("status setelah finish sukses = %s, want completed", lc.State())
	}

	// Restart dari status terminal.
	if err := lc.begin(StateTraining, 2, 3); err != nil {
		t.Fatalf("begin ulang dari completed: %v", err)
	}
	ctx, cancel := context.WithCancel(context.Background())
	cancel()
	lc.finish(ctx, ctx.Err())
	if lc.State() != StateCancelled {
		t.Fatalf("status setelah finish batal = %s, want cancelled", lc.State())
	}

	if err := lc.beginCheckpointing(); err != nil {
		t.Fatalf("beginCheckpointing dari cancelled: %v", err)
	}
	if err := lc.endCheckpointing(StateCompleted); err != nil {
		t.Fatalf("endCheckpointing ke completed: %v", err)
	}

	if err := lc.reset(); err != nil {
		t.Fatalf("reset dari completed: %v", err)
	}
	if lc.State() != StateInitialized || lc.Snapshot().EpochsTotal != 0 {
		t.Fatalf("status/progres setelah reset = %s / %+v", lc.State(), lc.Snapshot())
	}

	if err := lc.close(); err != nil {
		t.Fatalf("close: %v", err)
	}
	if err := lc.close(); err != nil {
		t.Fatalf("close kedua harus idempoten: %v", err)
	}
	if err := lc.begin(StateTraining, 1, 1); !errors.Is(err, errs.ErrInvalidState) {
		t.Fatalf("begin setelah close: %v, want ErrInvalidState", err)
	}
	if err := lc.reset(); !errors.Is(err, errs.ErrInvalidState) {
		t.Fatalf("reset setelah close: %v, want ErrInvalidState", err)
	}
}

func TestTrainerLifecycleCompleted(t *testing.T) {
	var trainer *Trainer
	var statesDuring []TrainerState
	step := func(ctx context.Context, epoch int, batchIndex int64) (float64, error) {
		statesDuring = append(statesDuring, trainer.State())
		return 1.0, nil
	}
	trainer = newLifecycleTrainer(t, 2, 3, step, nil)

	if _, err := trainer.Train(context.Background()); err != nil {
		t.Fatalf("Train: %v", err)
	}
	if trainer.State() != StateCompleted {
		t.Fatalf("State = %s, want completed", trainer.State())
	}
	for i, state := range statesDuring {
		if state != StateTraining {
			t.Errorf("langkah %d melihat status %s, want training", i, state)
		}
	}
	progress := trainer.Progress()
	if progress.EpochsCompleted != 2 || progress.Step != 6 || progress.Epoch != 2 ||
		progress.BatchIndex != 2 || progress.EpochsTotal != 2 || progress.BatchesPerEpoch != 3 {
		t.Fatalf("Progress = %+v", progress)
	}
}

func TestTrainerLifecycleCancelled(t *testing.T) {
	ctx, cancel := context.WithCancel(context.Background())
	defer cancel()

	var hooks []string
	callback := CallbackFunc(func(ctx context.Context, hook string, args ...any) error {
		hooks = append(hooks, hook)
		return nil
	})
	step := func(stepCtx context.Context, epoch int, batchIndex int64) (float64, error) {
		if batchIndex == 1 {
			cancel()
			return 0, stepCtx.Err()
		}
		return 1.0, nil
	}
	trainer := newLifecycleTrainer(t, 3, 4, step, callback)

	result, err := trainer.Train(ctx)
	if !errors.Is(err, context.Canceled) {
		t.Fatalf("Train error = %v, want context.Canceled", err)
	}
	if result == nil || !errors.Is(result.Error, context.Canceled) {
		t.Fatalf("result.Error = %v, want context.Canceled", result.Error)
	}
	if trainer.State() != StateCancelled {
		t.Fatalf("State = %s, want cancelled", trainer.State())
	}
	if progress := trainer.Progress(); progress.Step != 1 || progress.EpochsCompleted != 0 {
		t.Fatalf("Progress = %+v, want Step 1 dan epok selesai 0", progress)
	}
	trainEndSeen := false
	for _, hook := range hooks {
		if hook == "OnTrainEnd" {
			trainEndSeen = true
		}
	}
	if !trainEndSeen {
		t.Fatalf("OnTrainEnd tidak dipanggil pada jalur batal; kait: %v", hooks)
	}
}

func TestTrainerLifecycleFailedOnStepError(t *testing.T) {
	sentinel := errors.New("boom")
	step := func(ctx context.Context, epoch int, batchIndex int64) (float64, error) {
		return 0, sentinel
	}
	trainer := newLifecycleTrainer(t, 2, 2, step, nil)

	result, err := trainer.Train(context.Background())
	if !errors.Is(result.Error, sentinel) {
		t.Fatalf("result.Error = %v, want sentinel", result.Error)
	}
	_ = err
	if trainer.State() != StateFailed {
		t.Fatalf("State = %s, want failed", trainer.State())
	}
	if progress := trainer.Progress(); progress.Step != 0 {
		t.Fatalf("Progress.Step = %d, want 0", progress.Step)
	}
}

func TestTrainerLifecycleFailedOnCallbackError(t *testing.T) {
	sentinel := errors.New("callback boom")
	callback := CallbackFunc(func(ctx context.Context, hook string, args ...any) error {
		if hook == "OnBatchStart" {
			return sentinel
		}
		return nil
	})
	step := func(ctx context.Context, epoch int, batchIndex int64) (float64, error) {
		return 1.0, nil
	}
	trainer := newLifecycleTrainer(t, 1, 1, step, callback)

	if _, err := trainer.Train(context.Background()); !errors.Is(err, sentinel) {
		t.Fatalf("Train error = %v, want sentinel", err)
	}
	if trainer.State() != StateFailed {
		t.Fatalf("State = %s, want failed", trainer.State())
	}
}

func TestTrainerLifecyclePreCancelled(t *testing.T) {
	ctx, cancel := context.WithCancel(context.Background())
	cancel()

	calls := 0
	callback := CallbackFunc(func(ctx context.Context, hook string, args ...any) error {
		calls++
		return nil
	})
	step := func(ctx context.Context, epoch int, batchIndex int64) (float64, error) {
		return 1.0, nil
	}
	trainer := newLifecycleTrainer(t, 1, 1, step, callback)

	result, err := trainer.Train(ctx)
	if !errors.Is(err, context.Canceled) || !errors.Is(result.Error, context.Canceled) {
		t.Fatalf("err=%v result.Error=%v, want context.Canceled", err, result.Error)
	}
	if trainer.State() != StateCancelled {
		t.Fatalf("State = %s, want cancelled", trainer.State())
	}
	if calls != 0 {
		t.Fatalf("callback dipanggil %d kali pada konteks pra-batal, want 0", calls)
	}
}

func TestTrainerRestartAndReset(t *testing.T) {
	step := func(ctx context.Context, epoch int, batchIndex int64) (float64, error) {
		return 1.0, nil
	}
	trainer := newLifecycleTrainer(t, 2, 2, step, nil)

	for run := 1; run <= 2; run++ {
		if _, err := trainer.Train(context.Background()); err != nil {
			t.Fatalf("Train run %d: %v", run, err)
		}
		if progress := trainer.Progress(); progress.Step != 4 {
			t.Fatalf("run %d: Progress.Step = %d, want 4 (progres ter-reset)", run, progress.Step)
		}
	}

	if err := trainer.Reset(); err != nil {
		t.Fatalf("Reset: %v", err)
	}
	if trainer.State() != StateInitialized {
		t.Fatalf("State setelah Reset = %s, want initialized", trainer.State())
	}
	if progress := trainer.Progress(); progress.Step != 0 || progress.EpochsTotal != 0 {
		t.Fatalf("Progress setelah Reset = %+v, want nol", progress)
	}
}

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
