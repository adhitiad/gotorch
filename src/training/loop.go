package training

import (
	"context"
	"fmt"
	"time"

	"github.com/adhitiad/gotorch/src/errs"
	"github.com/adhitiad/gotorch/src/nn"
)

// TrainStepFunc memproses satu batch pelatihan: forward, backward, kembalikan loss.
type TrainStepFunc func(ctx context.Context, epoch int, batchIndex int64) (float64, error)

// EvalStepFunc memproses satu batch evaluasi: forward saja, kembalikan loss.
type EvalStepFunc func(ctx context.Context, batchIndex int64) (float64, error)

// TrainLoop menjalankan loop pelatihan dengan agregasi metrik. Ini adalah
// versi yangaware metrik dari Trainer yang sesuai untuk penggunaan lanjutan
// yang memerlukan pelacakan metrik per epok.
type TrainLoop struct {
	epochs     int
	numBatches int64
	step       TrainStepFunc
	metrics    *MetricSet
	callback   Callback
	module     nn.Module
	lc         *lifecycle
}

// TrainLoopOption menyesuaikan TrainLoop pada konstruksi.
type TrainLoopOption func(*TrainLoop)

// WithTrainModule mengikat modul yang dipakai langkah pelatihan. Selama Run,
// mode modul dipasang ke train dan mode sebelumnya dipulihkan setelahnya.
func WithTrainModule(module nn.Module) TrainLoopOption {
	return func(l *TrainLoop) { l.module = module }
}

// NewTrainLoop membentuk TrainLoop baru.
func NewTrainLoop(epochs int, numBatches int64, step TrainStepFunc, metrics *MetricSet, callback Callback, opts ...TrainLoopOption) (*TrainLoop, error) {
	if epochs <= 0 {
		return nil, fmt.Errorf("%w: epochs must be positive, got %d", errs.ErrInvalidArgument, epochs)
	}
	if numBatches <= 0 {
		return nil, fmt.Errorf("%w: numBatches must be positive, got %d", errs.ErrInvalidArgument, numBatches)
	}
	if step == nil {
		return nil, fmt.Errorf("%w: nil train step", errs.ErrInvalidArgument)
	}
	if metrics == nil {
		metrics = NewMetricSet(NewLossMetric())
	}
	if callback == nil {
		callback = CallbackFunc(func(ctx context.Context, hook string, args ...any) error { return nil })
	}
	loop := &TrainLoop{
		epochs:     epochs,
		numBatches: numBatches,
		step:       step,
		metrics:    metrics,
		callback:   callback,
		lc:         newLifecycle(),
	}
	for _, opt := range opts {
		if opt != nil {
			opt(loop)
		}
	}
	return loop, nil
}

// Run menjalankan loop pelatihan untuk jumlah epok yang dikonfigurasi.
// Siklus hidup dan semantik restart sama dengan Trainer.Train: Run hanya
// berjalan dari status initialized atau status terminal, dan status akhir
// run adalah completed, cancelled, atau failed.
func (l *TrainLoop) Run(ctx context.Context) (*TrainResult, error) {
	if l == nil {
		return nil, fmt.Errorf("%w: nil train loop", errs.ErrInvalidArgument)
	}
	if ctx == nil {
		return nil, context.Canceled
	}
	if err := l.lc.begin(StateTraining, l.epochs, l.numBatches); err != nil {
		return &TrainResult{Error: err}, err
	}
	defer enforceModuleMode(l.module, true)()

	start := time.Now()
	result := &TrainResult{}

	if err := l.callback.OnTrainStart(ctx, nil); err != nil {
		l.lc.finish(ctx, err)
		return result, err
	}

	for epoch := 1; epoch <= l.epochs; epoch++ {
		if l.lc.stopRequested() {
			break
		}
		if err := ctx.Err(); err != nil {
			result.Error = err
			break
		}

		epochStart := time.Now()
		epochResult := &EpochResult{Epoch: epoch}

		l.lc.setEpoch(epoch)
		if err := l.callback.OnEpochStart(ctx, epoch); err != nil {
			l.lc.finish(ctx, err)
			return result, err
		}

		l.metrics.Reset()

		stopped := false
		for batchIndex := int64(0); batchIndex < l.numBatches; batchIndex++ {
			if l.lc.stopRequested() {
				stopped = true
				break
			}
			if err := ctx.Err(); err != nil {
				result.Error = err
				break
			}

			l.lc.setBatch(batchIndex)
			if err := l.callback.OnBatchStart(ctx, epoch, batchIndex); err != nil {
				l.lc.finish(ctx, err)
				return result, err
			}

			loss, err := l.step(ctx, epoch, batchIndex)
			if err != nil {
				if cbErr := l.callback.OnBatchEnd(ctx, epoch, batchIndex, 0, err); cbErr != nil {
					l.lc.finish(ctx, cbErr)
					return result, cbErr
				}
				result.Error = err
				epochResult.Error = err
				break
			}

			l.metrics.Update("loss", loss, 1)

			if err := l.callback.OnBatchEnd(ctx, epoch, batchIndex, loss, nil); err != nil {
				l.lc.finish(ctx, err)
				return result, err
			}
			l.lc.completeBatch()
		}

		if stopped || result.Error != nil {
			break
		}

		epochResult.Loss = l.metrics.Value("loss")
		epochResult.BatchCount = l.numBatches
		epochResult.Duration = time.Since(epochStart)

		if err := l.callback.OnEpochEnd(ctx, epochResult); err != nil {
			l.lc.finish(ctx, err)
			return result, err
		}

		result.EpochsCompleted = epoch
		result.FinalLoss = epochResult.Loss
		result.EpochResults = append(result.EpochResults, *epochResult)
		l.lc.completeEpoch(epoch)
	}

	result.Duration = time.Since(start)

	if cbErr := l.callback.OnTrainEnd(ctx, result); cbErr != nil {
		l.lc.finish(ctx, cbErr)
		return result, cbErr
	}

	l.lc.finish(ctx, result.Error)
	return result, result.Error
}

// Metrics mengembalikan salinan set metrik.
func (l *TrainLoop) Metrics() *MetricSet {
	if l == nil {
		return nil
	}
	return l.metrics
}

// State mengembalikan status siklus hidup loop.
func (l *TrainLoop) State() TrainerState {
	if l == nil {
		return StateInitialized
	}
	return l.lc.State()
}

// Progress mengembalikan potret progres loop saat ini.
func (l *TrainLoop) Progress() Progress {
	if l == nil {
		return Progress{State: StateInitialized}
	}
	return l.lc.Snapshot()
}

// Reset mengembalikan loop ke status initialized dengan progres nol.
func (l *TrainLoop) Reset() error {
	if l == nil {
		return fmt.Errorf("%w: nil train loop", errs.ErrInvalidArgument)
	}
	return l.lc.reset()
}

// Close menutup loop secara permanen; Run setelah Close ditolak.
func (l *TrainLoop) Close() error {
	if l == nil {
		return fmt.Errorf("%w: nil train loop", errs.ErrInvalidArgument)
	}
	return l.lc.close()
}

// RequestStop meminta run yang sedang berjalan berhenti secara anggun pada
// batas batch/epok berikutnya (status akhir completed, hasil parsial).
func (l *TrainLoop) RequestStop() {
	if l == nil {
		return
	}
	l.lc.requestStop()
}

// EvalLoop menjalankan loop evaluasi tanpa backward pass.
type EvalLoop struct {
	numBatches int64
	step       EvalStepFunc
	metrics    *MetricSet
	module     nn.Module
	lc         *lifecycle
}

// EvalLoopOption menyesuaikan EvalLoop pada konstruksi.
type EvalLoopOption func(*EvalLoop)

// WithEvalModule mengikat modul yang dipakai langkah evaluasi. Selama Run,
// mode modul dipasang ke eval (sehingga perilaku acak seperti dropout
// nonaktif) dan mode sebelumnya dipulihkan setelahnya.
func WithEvalModule(module nn.Module) EvalLoopOption {
	return func(l *EvalLoop) { l.module = module }
}

// NewEvalLoop membentuk EvalLoop baru.
func NewEvalLoop(numBatches int64, step EvalStepFunc, metrics *MetricSet, opts ...EvalLoopOption) (*EvalLoop, error) {
	if numBatches <= 0 {
		return nil, fmt.Errorf("%w: numBatches must be positive, got %d", errs.ErrInvalidArgument, numBatches)
	}
	if step == nil {
		return nil, fmt.Errorf("%w: nil eval step", errs.ErrInvalidArgument)
	}
	if metrics == nil {
		metrics = NewMetricSet(NewLossMetric())
	}
	loop := &EvalLoop{
		numBatches: numBatches,
		step:       step,
		metrics:    metrics,
		lc:         newLifecycle(),
	}
	for _, opt := range opts {
		if opt != nil {
			opt(loop)
		}
	}
	return loop, nil
}

// Run menjalankan loop evaluasi untuk semua batch. Metrik direset di awal
// setiap Run, sehingga dengan langkah dan modul yang deterministik (modul
// terikat berada dalam mode eval), hasil antar-Run identik. Siklus hidup
// sama dengan loop pelatihan: status akhir adalah completed, cancelled,
// atau failed, dan Run dapat diulang dari status terminal sebagai restart.
func (l *EvalLoop) Run(ctx context.Context) (*EvalResult, error) {
	if l == nil {
		return nil, fmt.Errorf("%w: nil eval loop", errs.ErrInvalidArgument)
	}
	if ctx == nil {
		return nil, context.Canceled
	}
	if err := l.lc.begin(StateEvaluating, 1, l.numBatches); err != nil {
		return &EvalResult{Error: err}, err
	}
	defer enforceModuleMode(l.module, false)()

	start := time.Now()
	result := &EvalResult{}

	l.metrics.Reset()

	var completedBatches int64
	for batchIndex := int64(0); batchIndex < l.numBatches; batchIndex++ {
		if l.lc.stopRequested() {
			break
		}
		if err := ctx.Err(); err != nil {
			result.Error = err
			break
		}

		l.lc.setBatch(batchIndex)
		loss, err := l.step(ctx, batchIndex)
		if err != nil {
			result.Error = err
			break
		}

		l.metrics.Update("loss", loss, 1)
		l.lc.completeBatch()
		completedBatches++
	}

	result.Loss = l.metrics.Value("loss")
	result.BatchCount = completedBatches
	result.Duration = time.Since(start)
	result.Metrics = l.metrics.Values()

	l.lc.finish(ctx, result.Error)
	return result, result.Error
}

// EvalResult adalah hasil dari loop evaluasi.
type EvalResult struct {
	Loss       float64
	BatchCount int64
	Duration   time.Duration
	Metrics    map[string]float64
	Error      error
}

// State mengembalikan status siklus hidup loop evaluasi.
func (l *EvalLoop) State() TrainerState {
	if l == nil {
		return StateInitialized
	}
	return l.lc.State()
}

// Progress mengembalikan potret progres loop evaluasi saat ini.
func (l *EvalLoop) Progress() Progress {
	if l == nil {
		return Progress{State: StateInitialized}
	}
	return l.lc.Snapshot()
}

// Reset mengembalikan loop evaluasi ke status initialized dengan progres nol.
func (l *EvalLoop) Reset() error {
	if l == nil {
		return fmt.Errorf("%w: nil eval loop", errs.ErrInvalidArgument)
	}
	return l.lc.reset()
}

// Close menutup loop evaluasi secara permanen; Run setelah Close ditolak.
func (l *EvalLoop) Close() error {
	if l == nil {
		return fmt.Errorf("%w: nil eval loop", errs.ErrInvalidArgument)
	}
	return l.lc.close()
}

// RequestStop meminta run evaluasi yang sedang berjalan berhenti secara
// anggun pada batas batch berikutnya (status akhir completed).
func (l *EvalLoop) RequestStop() {
	if l == nil {
		return
	}
	l.lc.requestStop()
}
