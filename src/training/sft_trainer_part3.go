package training

import (
	"context"
	"fmt"
	"time"

	"github.com/adhitiad/gotorch/src/errs"
)

// Train menjalankan loop pelatihan SFT jalur sampel tunggal untuk
// jumlah epoch yang dikonfigurasi. Sampel kosong ditolak; setiap sampel
// adalah satu micro-batch berukuran 1 tanpa padding.
func (t *SFTTrainer) Train(ctx context.Context, samples []SFTSample) (*TrainResult, error) {
	if t == nil {
		return nil, fmt.Errorf("%w: SFT trainer tidak boleh nil", errs.ErrInvalidArgument)
	}
	if ctx == nil {
		return nil, context.Canceled
	}
	if len(samples) == 0 {
		return nil, fmt.Errorf("%w: samples tidak boleh kosong", errs.ErrInvalidArgument)
	}
	for i, sample := range samples {
		if len(sample.InputIDs) == 0 || len(sample.TargetIDs) == 0 {
			return nil, fmt.Errorf("%w: sample %d input/target ids tidak boleh kosong", errs.ErrInvalidArgument, i)
		}
		if int64(len(sample.InputIDs)+len(sample.TargetIDs)) > int64(t.config.MaxSeqLength) {
			return nil, fmt.Errorf("%w: sample %d sequence length %d melebihi max %d", errs.ErrInvalidArgument, i, len(sample.InputIDs)+len(sample.TargetIDs), t.config.MaxSeqLength)
		}
	}
	if t.forwardFn == nil {
		return nil, fmt.Errorf("%w: sampel tunggal memerlukan forward function; gunakan TrainBatches untuk trainer batch", errs.ErrInvalidArgument)
	}
	return t.runTraining(ctx, t.numBatches, func(stepCtx context.Context, batchIndex int64) (float64, error) {
		return t.trainStep(stepCtx, samples[batchIndex%int64(len(samples))])
	})
}

// TrainBatches menjalankan loop pelatihan SFT jalur batch untuk jumlah
// epoch yang dikonfigurasi. Setiap epoch mengiterasi batches dalam
// urutan yang diberikan. Batch kosong, batch tidak valid, atau trainer
// tanpa batch forward function untuk batch berpadding/berukuran >1
// ditolak sebelum langkah pertama.
func (t *SFTTrainer) TrainBatches(ctx context.Context, batches []SFTBatch) (*TrainResult, error) {
	if t == nil {
		return nil, fmt.Errorf("%w: SFT trainer tidak boleh nil", errs.ErrInvalidArgument)
	}
	if ctx == nil {
		return nil, context.Canceled
	}
	if len(batches) == 0 {
		return nil, fmt.Errorf("%w: batches tidak boleh kosong", errs.ErrInvalidArgument)
	}
	for i := range batches {
		if err := batches[i].Validate(); err != nil {
			return nil, fmt.Errorf("batch %d: %w", i, err)
		}
		if int64(batches[i].SeqLen) > int64(t.config.MaxSeqLength) {
			return nil, fmt.Errorf("%w: batch %d sequence length %d melebihi max %d", errs.ErrInvalidArgument, i, batches[i].SeqLen, t.config.MaxSeqLength)
		}
		if t.batchForwardFn == nil && (batches[i].BatchSize != 1 || hasPadding(batches[i].AttentionMask)) {
			return nil, fmt.Errorf("%w: batch %d berpadding/multi-baris memerlukan batch forward function", errs.ErrUnsupportedOperation, i)
		}
	}
	return t.runTraining(ctx, int64(len(batches)), func(stepCtx context.Context, batchIndex int64) (float64, error) {
		return t.trainStepBatch(stepCtx, batches[batchIndex])
	})
}

func hasPadding(attention []int64) bool {
	for _, a := range attention {
		if a == 0 {
			return true
		}
	}
	return false
}

// runTraining adalah loop epoch/batch bersama untuk kedua jalur. step
// menerima indeks batch dalam satu epoch.
func (t *SFTTrainer) runTraining(ctx context.Context, stepsPerEpoch int64, step func(stepCtx context.Context, batchIndex int64) (float64, error)) (*TrainResult, error) {
	if !t.running.CompareAndSwap(false, true) {
		return nil, fmt.Errorf("%w: concurrent training run on the same trainer", errs.ErrInvalidState)
	}
	defer t.running.Store(false)
	if t.model != nil {
		t.model.Train(true)
	}

	start := time.Now()
	result := &TrainResult{}

	if err := t.callback.OnTrainStart(ctx, nil); err != nil {
		return result, err
	}

	for epoch := 1; epoch <= t.config.Epochs; epoch++ {
		if err := ctx.Err(); err != nil {
			result.Error = err
			break
		}

		epochStart := time.Now()
		epochResult := &EpochResult{Epoch: epoch}

		if err := t.callback.OnEpochStart(ctx, epoch); err != nil {
			return result, err
		}

		var epochLoss float64
		var batchCount int64

		for batchIndex := int64(0); batchIndex < stepsPerEpoch; batchIndex++ {
			if err := ctx.Err(); err != nil {
				result.Error = err
				break
			}

			if err := t.callback.OnBatchStart(ctx, epoch, batchIndex); err != nil {
				t.discardAccumulation()
				return result, err
			}

			loss, err := step(ctx, batchIndex)
			if err != nil {
				if cbErr := t.callback.OnBatchEnd(ctx, epoch, batchIndex, 0, err); cbErr != nil {
					t.discardAccumulation()
					return result, cbErr
				}
				result.Error = err
				epochResult.Error = err
				break
			}

			if err := t.callback.OnBatchEnd(ctx, epoch, batchIndex, loss, nil); err != nil {
				t.discardAccumulation()
				return result, err
			}

			epochLoss += loss
			batchCount++
		}

		// Flush kelompok akumulasi parsial di akhir epoch sebelum
		// callback akhir epoch (mis. langkah scheduler recipe). Pada
		// error/kansel, kelompok parsial dibuang tanpa optimizer step.
		if result.Error == nil {
			if err := t.finishAccumulationGroup(ctx); err != nil {
				result.Error = err
				epochResult.Error = err
			}
		} else {
			t.discardAccumulation()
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
			return result, err
		}

		result.EpochsCompleted = epoch
		result.FinalLoss = epochLoss
		result.EpochResults = append(result.EpochResults, *epochResult)
	}

	result.Duration = time.Since(start)

	if cbErr := t.callback.OnTrainEnd(ctx, result); cbErr != nil {
		return result, cbErr
	}

	return result, result.Error
}
