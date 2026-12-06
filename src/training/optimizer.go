package training

import (
	"context"
	"fmt"
	"time"

	"github.com/adhitiad/gotorch/src/autograd"
	"github.com/adhitiad/gotorch/src/dtype"
	"github.com/adhitiad/gotorch/src/errs"
	"github.com/adhitiad/gotorch/src/nn"
	"github.com/adhitiad/gotorch/src/optim"
	"github.com/adhitiad/gotorch/src/tensor"
)

// OptimizerTrainer menggabungkan optim.Optimizer dan optim.Scheduler ke dalam
// loop pelatihan. Urutan per grup akumulasi yang dikendalikan trainer
// adalah: nolkan gradien tape, jalankan langkah tiap micro-batch
// (forward/backward pemilik langkah, gradien diskalakan rata-rata grup),
// pemeriksaan loss scaling, clipping gradien, lalu optimizer.Step;
// scheduler.Step dipanggil sekali di akhir setiap epok. Siklus hidupnya
// sama dengan Trainer.Train: Run hanya berjalan dari status initialized
// atau status terminal.
type OptimizerTrainer struct {
	epochs     int
	numBatches int64
	step       TrainStepFunc
	metrics    *MetricSet
	callback   Callback
	optimizer  optim.Optimizer
	scheduler  optim.Scheduler
	clipper    *GradientClipper
	gradNorm   *GradientNormMetric
	parameters []optim.Param
	tape       *autograd.Tape
	lc         *lifecycle
	accumSteps int
	scaler     *LossScaler
}

// NewOptimizerTrainer membentuk OptimizerTrainer baru.
func NewOptimizerTrainer(
	epochs int,
	numBatches int64,
	optimizer optim.Optimizer,
	parameters []optim.Param,
	clipNorm float64,
	scheduler optim.Scheduler,
	step TrainStepFunc,
	callback Callback,
	tape *autograd.Tape,
	opts ...OptimizerTrainerOption,
) (*OptimizerTrainer, error) {
	if epochs <= 0 {
		return nil, fmt.Errorf("%w: epochs must be positive, got %d", errs.ErrInvalidArgument, epochs)
	}
	if numBatches <= 0 {
		return nil, fmt.Errorf("%w: numBatches must be positive, got %d", errs.ErrInvalidArgument, numBatches)
	}
	if optimizer == nil {
		return nil, fmt.Errorf("%w: nil optimizer", errs.ErrInvalidArgument)
	}
	if len(parameters) == 0 {
		return nil, fmt.Errorf("%w: no parameters", errs.ErrInvalidArgument)
	}
	if step == nil {
		return nil, fmt.Errorf("%w: nil train step", errs.ErrInvalidArgument)
	}
	if tape == nil {
		return nil, fmt.Errorf("%w: nil tape", errs.ErrInvalidArgument)
	}

	metrics := NewMetricSet(NewLossMetric())
	var gradNorm *GradientNormMetric
	if clipNorm > 0 {
		gradNorm = NewGradientNormMetric()
		metrics.Add(gradNorm)
	}

	if callback == nil {
		callback = CallbackFunc(func(ctx context.Context, hook string, args ...any) error { return nil })
	}

	trainer := &OptimizerTrainer{
		epochs:     epochs,
		numBatches: numBatches,
		step:       step,
		metrics:    metrics,
		callback:   callback,
		optimizer:  optimizer,
		scheduler:  scheduler,
		clipper:    NewGradientClipper(clipNorm),
		gradNorm:   gradNorm,
		parameters: parameters,
		tape:       tape,
		lc:         newLifecycle(),
		accumSteps: 1,
	}
	for _, opt := range opts {
		if opt != nil {
			opt(trainer)
		}
	}
	if trainer.accumSteps < 1 {
		return nil, fmt.Errorf("%w: gradient accumulation steps must be positive, got %d", errs.ErrInvalidArgument, trainer.accumSteps)
	}
	return trainer, nil
}

// Run menjalankan loop pelatihan dengan integrasi optimizer dan scheduler.
// Langkah menerima context yang membawa *nn.Context grup berjalan (lihat
// NNContextFromContext); langkah yang membangun graf autograd harus
// memakainya agar gradiennya terbaca clipping/optimizer/loss scaler.
func (t *OptimizerTrainer) Run(ctx context.Context) (*TrainResult, error) {
	if t == nil {
		return nil, fmt.Errorf("%w: nil optimizer trainer", errs.ErrInvalidArgument)
	}
	if ctx == nil {
		return nil, context.Canceled
	}
	if err := t.lc.begin(StateTraining, t.epochs, t.numBatches); err != nil {
		return &TrainResult{Error: err}, err
	}

	start := time.Now()
	result := &TrainResult{}

	if err := t.callback.OnTrainStart(ctx, nil); err != nil {
		t.lc.finish(ctx, err)
		return result, err
	}

	for epoch := 1; epoch <= t.epochs; epoch++ {
		if t.lc.stopRequested() {
			break
		}
		if err := ctx.Err(); err != nil {
			result.Error = err
			break
		}

		epochStart := time.Now()
		epochResult := &EpochResult{Epoch: epoch}

		t.lc.setEpoch(epoch)
		if err := t.callback.OnEpochStart(ctx, epoch); err != nil {
			t.lc.finish(ctx, err)
			return result, err
		}

		t.metrics.Reset()

		var groupCtx *nn.Context
		var err error
		var groupMicros int64
		stopped := false
		stepCtx := ctx
		for batchIndex := int64(0); batchIndex < t.numBatches; batchIndex++ {
			if t.lc.stopRequested() {
				stopped = true
				break
			}
			if err := ctx.Err(); err != nil {
				result.Error = err
				break
			}

			t.lc.setBatch(batchIndex)
			if err := t.callback.OnBatchStart(ctx, epoch, batchIndex); err != nil {
				t.lc.finish(ctx, err)
				return result, err
			}

			// Awal grup akumulasi baru: nolkan gradien dan siapkan
			// nn.Context segar untuk grup ini. Context yang sama dipakai
			// langkah (lewat ctx), clipping, dan optimizer, sehingga
			// gradien graf pemilik langkah terbaca trainer; context segar
			// per grup memastikan snapshot variabel parameter mutakhir.
			groupStart := batchIndex - batchIndex%int64(t.accumSteps)
			if batchIndex == groupStart {
				if err := t.tape.ZeroGrad(); err != nil {
					if cbErr := t.callback.OnBatchEnd(ctx, epoch, batchIndex, 0, err); cbErr != nil {
						t.lc.finish(ctx, cbErr)
						return result, cbErr
					}
					result.Error = err
					epochResult.Error = err
					break
				}
				groupCtx, err = nn.NewContext(t.tape)
				if err != nil {
					if cbErr := t.callback.OnBatchEnd(ctx, epoch, batchIndex, 0, err); cbErr != nil {
						t.lc.finish(ctx, cbErr)
						return result, cbErr
					}
					result.Error = err
					epochResult.Error = err
					break
				}
				stepCtx = context.WithValue(ctx, nnContextKey{}, groupCtx)
			}
			if batchIndex == groupStart {
				groupMicros = 0
			}
			groupSize := int64(t.accumSteps)
			if remaining := t.numBatches - groupStart; remaining < groupSize {
				groupSize = remaining
			}
			lastInGroup := batchIndex == groupStart+groupSize-1

			loss, err := t.step(stepCtx, epoch, batchIndex)
			if err != nil {
				if cbErr := t.callback.OnBatchEnd(ctx, epoch, batchIndex, 0, err); cbErr != nil {
					t.lc.finish(ctx, cbErr)
					return result, cbErr
				}
				result.Error = err
				epochResult.Error = err
				break
			}

			groupMicros++
			t.metrics.Update("loss", loss, 1)

			if lastInGroup {
				// Weighting seragam eksak: gradien grup yang terakumulasi
				// mentah di tape dirata-ratakan sekali di akhir grup
				// (menskalakan per micro akan menggandakan pembagian pada
				// micro awal karena gradien tape bersifat kumulatif).
				if t.accumSteps > 1 {
					if err := ScaleGradients(groupCtx, t.parameters, 1/float64(groupMicros)); err != nil {
						if cbErr := t.callback.OnBatchEnd(ctx, epoch, batchIndex, loss, err); cbErr != nil {
							t.lc.finish(ctx, cbErr)
							return result, cbErr
						}
						result.Error = err
						epochResult.Error = err
						break
					}
				}
				skipStep := false
				if t.scaler != nil {
					foundInf, scalerErr := t.scaler.UnscaleAndCheck(groupCtx, t.parameters)
					if scalerErr != nil {
						if cbErr := t.callback.OnBatchEnd(ctx, epoch, batchIndex, loss, scalerErr); cbErr != nil {
							t.lc.finish(ctx, cbErr)
							return result, cbErr
						}
						result.Error = scalerErr
						epochResult.Error = scalerErr
						break
					}
					skipStep = t.scaler.Update(foundInf)
				}
				if !skipStep {
					// Clipping gradien sebelum optimizer step.
					globalNorm, _, clipErr := t.clipper.Clip(groupCtx, t.parameters)
					if clipErr != nil {
						if cbErr := t.callback.OnBatchEnd(ctx, epoch, batchIndex, loss, clipErr); cbErr != nil {
							t.lc.finish(ctx, cbErr)
							return result, cbErr
						}
						result.Error = clipErr
						epochResult.Error = clipErr
						break
					}
					if t.gradNorm != nil {
						t.gradNorm.SetValue(globalNorm)
					}

					// Optimizer memperbarui parameter.
					if err := t.optimizer.Step(groupCtx, t.parameters); err != nil {
						if cbErr := t.callback.OnBatchEnd(ctx, epoch, batchIndex, loss, err); cbErr != nil {
							t.lc.finish(ctx, cbErr)
							return result, cbErr
						}
						result.Error = err
						epochResult.Error = err
						break
					}
				}
			}

			if err := t.callback.OnBatchEnd(ctx, epoch, batchIndex, loss, nil); err != nil {
				t.lc.finish(ctx, err)
				return result, err
			}
			t.lc.completeBatch()
		}

		if stopped || result.Error != nil {
			break
		}

		epochResult.Loss = t.metrics.Value("loss")
		epochResult.BatchCount = t.numBatches
		epochResult.Duration = time.Since(epochStart)

		if err := t.callback.OnEpochEnd(ctx, epochResult); err != nil {
			t.lc.finish(ctx, err)
			return result, err
		}

		result.EpochsCompleted = epoch
		result.FinalLoss = epochResult.Loss
		result.EpochResults = append(result.EpochResults, *epochResult)

		// Scheduler step di akhir setiap epok.
		if t.scheduler != nil {
			if err := t.scheduler.Step(t.optimizer); err != nil {
				t.lc.finish(ctx, err)
				return result, err
			}
		}
		t.lc.completeEpoch(epoch)
	}

	result.Duration = time.Since(start)

	if cbErr := t.callback.OnTrainEnd(ctx, result); cbErr != nil {
		t.lc.finish(ctx, cbErr)
		return result, cbErr
	}

	t.lc.finish(ctx, result.Error)
	return result, result.Error
}

// Optimizer mengembalikan optim.Optimizer yang digunakan.
func (t *OptimizerTrainer) Optimizer() optim.Optimizer {
	if t == nil {
		return nil
	}
	return t.optimizer
}

// Scheduler mengembalikan optim.Scheduler yang digunakan, atau nil.
func (t *OptimizerTrainer) Scheduler() optim.Scheduler {
	if t == nil {
		return nil
	}
	return t.scheduler
}

// Metrics mengembalikan set metrik.
func (t *OptimizerTrainer) Metrics() *MetricSet {
	if t == nil {
		return nil
	}
	return t.metrics
}

// State mengembalikan status siklus hidup trainer optimizer.
func (t *OptimizerTrainer) State() TrainerState {
	if t == nil {
		return StateInitialized
	}
	return t.lc.State()
}

// Progress mengembalikan potret progres trainer optimizer saat ini.
func (t *OptimizerTrainer) Progress() Progress {
	if t == nil {
		return Progress{State: StateInitialized}
	}
	return t.lc.Snapshot()
}

// Reset mengembalikan trainer optimizer ke status initialized dengan
// progres nol. State optimizer dan scheduler tidak diubah oleh Reset.
func (t *OptimizerTrainer) Reset() error {
	if t == nil {
		return fmt.Errorf("%w: nil optimizer trainer", errs.ErrInvalidArgument)
	}
	return t.lc.reset()
}

// Close menutup trainer optimizer secara permanen; Run setelah Close
// ditolak. Close tidak menutup optimizer, scheduler, atau tape milik
// pemanggil.
func (t *OptimizerTrainer) Close() error {
	if t == nil {
		return fmt.Errorf("%w: nil optimizer trainer", errs.ErrInvalidArgument)
	}
	return t.lc.close()
}

// RequestStop meminta run yang sedang berjalan berhenti secara anggun pada
// batas batch/epok berikutnya (status akhir completed, hasil parsial).
func (t *OptimizerTrainer) RequestStop() {
	if t == nil {
		return
	}
	t.lc.requestStop()
}

// readFloatValues membaca nilai float64 dari tensor.
func readFloatValues(value *tensor.Tensor) ([]float64, error) {
	metadata, err := value.Metadata()
	if err != nil {
		return nil, err
	}
	switch metadata.DType() {
	case dtype.Float64:
		return tensor.Read[float64](value)
	case dtype.Float32:
		items, err := tensor.Read[float32](value)
		if err != nil {
			return nil, err
		}
		result := make([]float64, len(items))
		for i, item := range items {
			result[i] = float64(item)
		}
		return result, nil
	default:
		return nil, errs.ErrUnsupportedDType
	}
}

// tensorFromFloat64 membentuk tensor 1-D dari slice float64.
func tensorFromFloat64(values []float64) (*tensor.Tensor, error) {
	return tensor.From[float64](values, int64(len(values)))
}
