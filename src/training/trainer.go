package training

import (
	"context"
	"fmt"
	"time"

	"github.com/adhitiad/gotorch/src/errs"
)

// TrainStep memproses satu batch pelatihan: forward, hitung loss, backward,
// dan kembalikan loss. Implementasi bertanggung jawab untuk nol-kan gradien
// sebelum backward jika diperlukan oleh optimizer.
type TrainStep func(ctx context.Context, epoch int, batchIndex int64) (float64, error)

// Trainer menjalankan siklus pelatihan dengan konfigurasi, callback, dan
// pengelolaan loop yang terdefinisi. Nilai nol tidak valid; gunakan NewTrainer.
type Trainer struct {
	config     *Config
	step       TrainStep
	callback   Callback
	numBatches int64
}

// NewTrainer membentuk Trainer baru. config, step, dan callback harus non-nil.
// Callback nil diubah menjadi no-op CallbackFunc. numBatches adalah jumlah
// batch dalam satu epok dan harus positif.
func NewTrainer(config *Config, step TrainStep, callback Callback, numBatches int64) (*Trainer, error) {
	if config == nil {
		return nil, fmt.Errorf("%w: nil config", errs.ErrInvalidArgument)
	}
	if err := config.Validate(); err != nil {
		return nil, err
	}
	if step == nil {
		return nil, fmt.Errorf("%w: nil train step", errs.ErrInvalidArgument)
	}
	if numBatches <= 0 {
		return nil, fmt.Errorf("%w: numBatches must be positive, got %d", errs.ErrInvalidArgument, numBatches)
	}
	if callback == nil {
		callback = CallbackFunc(func(ctx context.Context, hook string, args ...any) error { return nil })
	}
	return &Trainer{
		config:     config,
		step:       step,
		callback:   callback,
		numBatches: numBatches,
	}, nil
}

// Config mengembalikan salinan konfigurasi pelatihan.
func (t *Trainer) Config() *Config {
	if t == nil {
		return nil
	}
	return t.config
}

// Train menjalankan loop pelatihan untuk jumlah epok yang dikonfigurasi.
// Setiap epok memproses semua batch melalui TrainStep. Context diteruskan ke
// semua langkah dan callback; pembatalan dihormati pada batas aman.
// Loop berhenti pada error fatal atau pembatalan konteks.
func (t *Trainer) Train(ctx context.Context) (*TrainResult, error) {
	if t == nil {
		return nil, fmt.Errorf("%w: nil trainer", errs.ErrInvalidArgument)
	}
	if ctx == nil {
		return &TrainResult{Error: context.Canceled}, context.Canceled
	}
	if err := ctx.Err(); err != nil {
		return &TrainResult{Error: err}, err
	}

	start := time.Now()
	result := &TrainResult{}

	// Panggil OnTrainStart.
	if err := t.callback.OnTrainStart(ctx, t.config); err != nil {
		return result, fmt.Errorf("%w: OnTrainStart: %v", err, err)
	}

	for epoch := 1; epoch <= t.config.Epochs; epoch++ {
		// Periksa pembatalan sebelum setiap epok.
		if err := ctx.Err(); err != nil {
			result.Error = err
			break
		}

		epochStart := time.Now()
		epochResult := &EpochResult{Epoch: epoch}

		if err := t.callback.OnEpochStart(ctx, epoch); err != nil {
			return result, fmt.Errorf("%w: OnEpochStart epoch %d: %v", err, epoch, err)
		}

		var epochLoss float64
		var batchCount int64

		for batchIndex := int64(0); batchIndex < t.numBatches; batchIndex++ {
			// Periksa pembatalan sebelum setiap batch.
			if err := ctx.Err(); err != nil {
				result.Error = err
				break
			}

			if err := t.callback.OnBatchStart(ctx, epoch, batchIndex); err != nil {
				return result, fmt.Errorf("%w: OnBatchStart epoch %d batch %d: %v", err, epoch, batchIndex, err)
			}

			loss, err := t.step(ctx, epoch, batchIndex)
			if err != nil {
				if cbErr := t.callback.OnBatchEnd(ctx, epoch, batchIndex, 0, err); cbErr != nil {
					return result, fmt.Errorf("%w: OnBatchEnd epoch %d batch %d: %v", cbErr, epoch, batchIndex, cbErr)
				}
				if ctx.Err() != nil {
					result.Error = ctx.Err()
				} else {
					result.Error = err
				}
				epochResult.Error = err
				if cbErr := t.callback.OnEpochEnd(ctx, epochResult); cbErr != nil {
					return result, fmt.Errorf("%w: OnEpochEnd epoch %d: %v", cbErr, epoch, cbErr)
				}
				break
			}

			if err := t.callback.OnBatchEnd(ctx, epoch, batchIndex, loss, nil); err != nil {
				return result, fmt.Errorf("%w: OnBatchEnd epoch %d batch %d: %v", err, epoch, batchIndex, err)
			}

			epochLoss += loss
			batchCount++
		}

		if result.Error != nil {
			break
		}

		if batchCount > 0 {
			epochLoss /= float64(batchCount)
		}
		epochResult.Loss = epochLoss
		epochResult.BatchCount = batchCount
		epochResult.Duration = time.Since(epochStart)

		if err := t.callback.OnEpochEnd(ctx, epochResult); err != nil {
			return result, fmt.Errorf("%w: OnEpochEnd epoch %d: %v", err, epoch, err)
		}

		result.EpochsCompleted = epoch
		result.FinalLoss = epochLoss
		result.EpochResults = append(result.EpochResults, *epochResult)
	}

	result.Duration = time.Since(start)

	// Panggil OnTrainEnd selalu, meski pelatihan gagal.
	if cbErr := t.callback.OnTrainEnd(ctx, result); cbErr != nil {
		return result, cbErr
	}

	return result, result.Error
}
