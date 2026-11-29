package training

import (
	"context"
	"fmt"
	"time"

	"github.com/adhitiad/gotorch/src/errs"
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
}

// NewTrainLoop membentuk TrainLoop baru.
func NewTrainLoop(epochs int, numBatches int64, step TrainStepFunc, metrics *MetricSet, callback Callback) (*TrainLoop, error) {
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
	return &TrainLoop{
		epochs:     epochs,
		numBatches: numBatches,
		step:       step,
		metrics:    metrics,
		callback:   callback,
	}, nil
}

// Run menjalankan loop pelatihan untuk jumlah epok yang dikonfigurasi.
func (l *TrainLoop) Run(ctx context.Context) (*TrainResult, error) {
	if l == nil {
		return nil, fmt.Errorf("%w: nil train loop", errs.ErrInvalidArgument)
	}
	if ctx == nil {
		return nil, context.Canceled
	}

	start := time.Now()
	result := &TrainResult{}

	if err := l.callback.OnTrainStart(ctx, nil); err != nil {
		return result, err
	}

	for epoch := 1; epoch <= l.epochs; epoch++ {
		if err := ctx.Err(); err != nil {
			result.Error = err
			break
		}

		epochStart := time.Now()
		epochResult := &EpochResult{Epoch: epoch}

		if err := l.callback.OnEpochStart(ctx, epoch); err != nil {
			return result, err
		}

		l.metrics.Reset()

		for batchIndex := int64(0); batchIndex < l.numBatches; batchIndex++ {
			if err := ctx.Err(); err != nil {
				result.Error = err
				break
			}

			if err := l.callback.OnBatchStart(ctx, epoch, batchIndex); err != nil {
				return result, err
			}

			loss, err := l.step(ctx, epoch, batchIndex)
			if err != nil {
				if cbErr := l.callback.OnBatchEnd(ctx, epoch, batchIndex, 0, err); cbErr != nil {
					return result, cbErr
				}
				result.Error = err
				epochResult.Error = err
				break
			}

			l.metrics.Update("loss", loss, 1)

			if err := l.callback.OnBatchEnd(ctx, epoch, batchIndex, loss, nil); err != nil {
				return result, err
			}
		}

		if result.Error != nil {
			break
		}

		epochResult.Loss = l.metrics.Value("loss")
		epochResult.BatchCount = l.numBatches
		epochResult.Duration = time.Since(epochStart)

		if err := l.callback.OnEpochEnd(ctx, epochResult); err != nil {
			return result, err
		}

		result.EpochsCompleted = epoch
		result.FinalLoss = epochResult.Loss
		result.EpochResults = append(result.EpochResults, *epochResult)
	}

	result.Duration = time.Since(start)

	if cbErr := l.callback.OnTrainEnd(ctx, result); cbErr != nil {
		return result, cbErr
	}

	return result, result.Error
}

// Metrics mengembalikan salinan set metrik.
func (l *TrainLoop) Metrics() *MetricSet {
	if l == nil {
		return nil
	}
	return l.metrics
}

// EvalLoop menjalankan loop evaluasi tanpa backward pass.
type EvalLoop struct {
	numBatches int64
	step       EvalStepFunc
	metrics    *MetricSet
}

// NewEvalLoop membentuk EvalLoop baru.
func NewEvalLoop(numBatches int64, step EvalStepFunc, metrics *MetricSet) (*EvalLoop, error) {
	if numBatches <= 0 {
		return nil, fmt.Errorf("%w: numBatches must be positive, got %d", errs.ErrInvalidArgument, numBatches)
	}
	if step == nil {
		return nil, fmt.Errorf("%w: nil eval step", errs.ErrInvalidArgument)
	}
	if metrics == nil {
		metrics = NewMetricSet(NewLossMetric())
	}
	return &EvalLoop{
		numBatches: numBatches,
		step:       step,
		metrics:    metrics,
	}, nil
}

// Run menjalankan loop evaluasi untuk semua batch.
func (l *EvalLoop) Run(ctx context.Context) (*EvalResult, error) {
	if l == nil {
		return nil, fmt.Errorf("%w: nil eval loop", errs.ErrInvalidArgument)
	}
	if ctx == nil {
		return nil, context.Canceled
	}

	start := time.Now()
	result := &EvalResult{}

	l.metrics.Reset()

	for batchIndex := int64(0); batchIndex < l.numBatches; batchIndex++ {
		if err := ctx.Err(); err != nil {
			result.Error = err
			break
		}

		loss, err := l.step(ctx, batchIndex)
		if err != nil {
			result.Error = err
			break
		}

		l.metrics.Update("loss", loss, 1)
	}

	result.Loss = l.metrics.Value("loss")
	result.BatchCount = l.numBatches
	result.Duration = time.Since(start)
	result.Metrics = l.metrics.Values()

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
