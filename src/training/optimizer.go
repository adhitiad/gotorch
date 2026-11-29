package training

import (
	"context"
	"fmt"
	"math"
	"sync"
	"time"

	"github.com/adhitiad/gotorch/src/autograd"
	"github.com/adhitiad/gotorch/src/dtype"
	"github.com/adhitiad/gotorch/src/errs"
	"github.com/adhitiad/gotorch/src/nn"
	"github.com/adhitiad/gotorch/src/optim"
	"github.com/adhitiad/gotorch/src/tensor"
)

// GradientClipper membatasi norma global gradien untuk mencegah meledaknya gradien.
type GradientClipper struct {
	maxNorm float64
}

// NewGradientClipper membentuk GradientClipper dengan norma maksimum.
// Nilai maxNorm nol atau negatif berarti tidak ada clipping.
func NewGradientClipper(maxNorm float64) *GradientClipper {
	return &GradientClipper{maxNorm: maxNorm}
}

// Clip membaca gradien dari semua variabel, menghitung norma global, dan jika
// melebihi maxNorm, menskalakan gradien agar norma sama dengan maxNorm.
// Mengembalikan norma global sebelum clipping dan faktor skala yang diterapkan.
func (c *GradientClipper) Clip(ctx *nn.Context, parameters []optim.Param) (globalNorm float64, scale float64, err error) {
	if c.maxNorm <= 0 {
		return 0, 1, nil
	}

	var sumSq float64
	for _, p := range parameters {
		variable, err := ctx.Variable(p.Parameter)
		if err != nil {
			return 0, 0, err
		}
		grad, err := variable.Grad()
		if err != nil {
			if err == errs.ErrNoGradient {
				continue
			}
			return 0, 0, err
		}
		values, err := readFloatValues(grad)
		grad.Close()
		if err != nil {
			return 0, 0, err
		}
		for _, v := range values {
			sumSq += v * v
		}
	}

	globalNorm = math.Sqrt(sumSq)
	scale = 1.0
	if globalNorm > c.maxNorm {
		scale = c.maxNorm / globalNorm
		for _, p := range parameters {
			variable, err := ctx.Variable(p.Parameter)
			if err != nil {
				return 0, 0, err
			}
			grad, err := variable.Grad()
			if err != nil {
				if err == errs.ErrNoGradient {
					continue
				}
				return 0, 0, err
			}
			values, err := readFloatValues(grad)
			grad.Close()
			if err != nil {
				return 0, 0, err
			}
			for i := range values {
				values[i] *= scale
			}
			scaled, err := tensorFromFloat64(values)
			if err != nil {
				return 0, 0, err
			}
			// SetGrad takes ownership of scaled; do not close it here.
			if err := variable.SetGrad(scaled); err != nil {
				scaled.Close()
				return 0, 0, err
			}
		}
	}

	return globalNorm, scale, nil
}

// OptimizerTrainer menggabungkan optim.Optimizer dan optim.Scheduler ke dalam
// loop pelatihan. Setelah backward dan clipping gradien, ia memanggil
// optimizer.Step untuk setiap batch dan scheduler.Step untuk setiap epok.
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
	ctx        *nn.Context
	tape       *autograd.Tape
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

	return &OptimizerTrainer{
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
		ctx:        &nn.Context{Tape: tape},
		tape:       tape,
	}, nil
}

// Run menjalankan loop pelatihan dengan integrasi optimizer dan scheduler.
func (t *OptimizerTrainer) Run(ctx context.Context) (*TrainResult, error) {
	if t == nil {
		return nil, fmt.Errorf("%w: nil optimizer trainer", errs.ErrInvalidArgument)
	}
	if ctx == nil {
		return nil, context.Canceled
	}

	start := time.Now()
	result := &TrainResult{}

	if err := t.callback.OnTrainStart(ctx, nil); err != nil {
		return result, err
	}

	for epoch := 1; epoch <= t.epochs; epoch++ {
		if err := ctx.Err(); err != nil {
			result.Error = err
			break
		}

		epochStart := time.Now()
		epochResult := &EpochResult{Epoch: epoch}

		if err := t.callback.OnEpochStart(ctx, epoch); err != nil {
			return result, err
		}

		t.metrics.Reset()

		for batchIndex := int64(0); batchIndex < t.numBatches; batchIndex++ {
			if err := ctx.Err(); err != nil {
				result.Error = err
				break
			}

			if err := t.callback.OnBatchStart(ctx, epoch, batchIndex); err != nil {
				return result, err
			}

			loss, err := t.step(ctx, epoch, batchIndex)
			if err != nil {
				if cbErr := t.callback.OnBatchEnd(ctx, epoch, batchIndex, 0, err); cbErr != nil {
					return result, cbErr
				}
				result.Error = err
				epochResult.Error = err
				break
			}

			t.metrics.Update("loss", loss, 1)

			// Clipping gradien sebelum optimizer step.
			globalNorm, _, err := t.clipper.Clip(t.ctx, t.parameters)
			if err != nil {
				if cbErr := t.callback.OnBatchEnd(ctx, epoch, batchIndex, loss, err); cbErr != nil {
					return result, cbErr
				}
				result.Error = err
				epochResult.Error = err
				break
			}
			if t.gradNorm != nil {
				t.gradNorm.SetValue(globalNorm)
			}

			// Optimizer memperbarui parameter.
			if err := t.optimizer.Step(t.ctx, t.parameters); err != nil {
				if cbErr := t.callback.OnBatchEnd(ctx, epoch, batchIndex, loss, err); cbErr != nil {
					return result, cbErr
				}
				result.Error = err
				epochResult.Error = err
				break
			}

			if err := t.callback.OnBatchEnd(ctx, epoch, batchIndex, loss, nil); err != nil {
				return result, err
			}
		}

		if result.Error != nil {
			break
		}

		epochResult.Loss = t.metrics.Value("loss")
		epochResult.BatchCount = t.numBatches
		epochResult.Duration = time.Since(epochStart)

		if err := t.callback.OnEpochEnd(ctx, epochResult); err != nil {
			return result, err
		}

		result.EpochsCompleted = epoch
		result.FinalLoss = epochResult.Loss
		result.EpochResults = append(result.EpochResults, *epochResult)

		// Scheduler step di akhir setiap epok.
		if t.scheduler != nil {
			if err := t.scheduler.Step(t.optimizer); err != nil {
				return result, err
			}
		}
	}

	result.Duration = time.Since(start)

	if cbErr := t.callback.OnTrainEnd(ctx, result); cbErr != nil {
		return result, cbErr
	}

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

// GradientNormMetric melacak norma gradien global terakhir.
type GradientNormMetric struct {
	mu    sync.Mutex
	value float64
}

// NewGradientNormMetric membentuk GradientNormMetric baru.
func NewGradientNormMetric() *GradientNormMetric {
	return &GradientNormMetric{}
}

// Name implements Metric.
func (m *GradientNormMetric) Name() string { return "grad_norm" }

// Value implements Metric.
func (m *GradientNormMetric) Value() float64 {
	m.mu.Lock()
	defer m.mu.Unlock()
	return m.value
}

// Update implements Metric (digunakan melalui SetValue secara langsung).
func (m *GradientNormMetric) Update(loss float64, batchSize int) {
	// Tidak ada yang dilakukan; gunakan SetValue.
}

// SetValue menetukan norma gradien.
func (m *GradientNormMetric) SetValue(v float64) {
	m.mu.Lock()
	defer m.mu.Unlock()
	m.value = v
}

// Reset implements Metric.
func (m *GradientNormMetric) Reset() {
	m.mu.Lock()
	defer m.mu.Unlock()
	m.value = 0
}
