package training

import (
	"context"
	"errors"
	"fmt"
	"io"
	"time"

	"github.com/adhitiad/gotorch/src/data"
	"github.com/adhitiad/gotorch/src/errs"
)

// BatchEvalStepFunc menghitung loss satu batch evaluasi dan bobotnya
// (jumlah sampel atau token). Bobot <= 0 berarti jumlah sampel batch.
// Langkah evaluasi tidak boleh memutasi parameter model.
type BatchEvalStepFunc func(ctx context.Context, batch *data.Batch) (loss float64, weight int64, err error)

// EvaluateBatches menstreaming seluruh loader satu lintasan dengan langkah
// evaluasi dan mengembalikan ringkasan metrik berbobot. Metrik direset di
// awal, sehingga evaluasi berulang dengan langkah deterministik
// menghasilkan ringkasan yang identik. Metrics nil berarti MetricSet
// dengan LossMetric baru khusus panggilan ini.
func EvaluateBatches(ctx context.Context, loader *data.DataLoader, step BatchEvalStepFunc, metrics *MetricSet) (*EvalResult, error) {
	if ctx == nil {
		return nil, context.Canceled
	}
	if loader == nil {
		return nil, fmt.Errorf("%w: nil data loader", errs.ErrInvalidArgument)
	}
	if step == nil {
		return nil, fmt.Errorf("%w: nil eval step", errs.ErrInvalidArgument)
	}
	if metrics == nil {
		metrics = NewMetricSet(NewLossMetric())
	}

	start := time.Now()
	result := &EvalResult{}
	metrics.Reset()

	iterator, err := loader.Iterate(ctx)
	if err != nil {
		result.Error = err
		result.Duration = time.Since(start)
		return result, err
	}
	defer func() { _ = iterator.Close() }()

	var batchCount int64
	for {
		batch, err := iterator.Next(ctx)
		if errors.Is(err, io.EOF) {
			break
		}
		if err != nil {
			result.Error = err
			break
		}
		loss, weight, stepErr := step(ctx, batch)
		if stepErr != nil {
			result.Error = stepErr
			break
		}
		if weight <= 0 {
			weight = int64(batch.Len())
		}
		metrics.Update("loss", loss, int(weight))
		batchCount++
	}

	result.Loss = metrics.Value("loss")
	result.BatchCount = batchCount
	result.Duration = time.Since(start)
	result.Metrics = metrics.Values()
	return result, result.Error
}

// StreamingEvaluator adalah evaluator yang dapat dipakai ulang di atas satu
// DataLoader dan satu langkah evaluasi batch.
type StreamingEvaluator struct {
	loader  *data.DataLoader
	step    BatchEvalStepFunc
	metrics *MetricSet
}

// NewStreamingEvaluator membentuk StreamingEvaluator. Metrics nil berarti
// MetricSet dengan LossMetric baru yang dipakai ulang antar-evaluasi
// (direset setiap Evaluate).
func NewStreamingEvaluator(loader *data.DataLoader, step BatchEvalStepFunc, metrics *MetricSet) (*StreamingEvaluator, error) {
	if loader == nil {
		return nil, fmt.Errorf("%w: nil data loader", errs.ErrInvalidArgument)
	}
	if step == nil {
		return nil, fmt.Errorf("%w: nil eval step", errs.ErrInvalidArgument)
	}
	if metrics == nil {
		metrics = NewMetricSet(NewLossMetric())
	}
	return &StreamingEvaluator{loader: loader, step: step, metrics: metrics}, nil
}

// Evaluate menjalankan satu lintasan evaluasi streaming penuh.
func (e *StreamingEvaluator) Evaluate(ctx context.Context) (*EvalResult, error) {
	if e == nil {
		return nil, fmt.Errorf("%w: nil streaming evaluator", errs.ErrInvalidArgument)
	}
	return EvaluateBatches(ctx, e.loader, e.step, e.metrics)
}

// Metrics mengembalikan MetricSet evaluator.
func (e *StreamingEvaluator) Metrics() *MetricSet {
	if e == nil {
		return nil
	}
	return e.metrics
}
