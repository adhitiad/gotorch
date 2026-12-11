// Package training menyediakan loop pelatihan, metrik, optimizer integration,
// checkpoint, dan training khusus untuk P8 (Training & Inference Runtime).
package training

import (
	"context"
	"fmt"
	"time"

	"github.com/adhitiad/gotorch/src/autograd"
	"github.com/adhitiad/gotorch/src/errs"
	"github.com/adhitiad/gotorch/src/nn"
	"github.com/adhitiad/gotorch/src/optim"
	"github.com/adhitiad/gotorch/src/tensor"
)

// SFTConfig mengonfigurasi SFT (Supervised Fine-Tuning) trainer.
type SFTConfig struct {
	// Epochs adalah jumlah epoch pelatihan.
	Epochs int
	// LearningRate adalah learning rate awal.
	LearningRate float64
	// GradientAccumulationSteps adalah jumlah step sebelum optimizer step.
	// 1 berarti tidak ada gradient accumulation.
	GradientAccumulationSteps int
	// MaxSeqLength adalah panjang sequence maksimum (token yang melebihi akan dipotong).
	MaxSeqLength int
	// Packing adalah apakah sequence packing diaktifkan (menggabungkan
	// multiple sample pendek menjadi satu batch untuk efisiensi).
	Packing bool
	// GradientClipNorm adalah norma clipping gradien. 0 atau negatif berarti nonaktif.
	GradientClipNorm float64
}

// DefaultSFTConfig mengembalikan konfigurasi SFT default.
func DefaultSFTConfig() SFTConfig {
	return SFTConfig{
		Epochs:                    1,
		LearningRate:              1e-4,
		GradientAccumulationSteps: 1,
		MaxSeqLength:              2048,
		Packing:                   false,
		GradientClipNorm:          0,
	}
}

// Validate memeriksa konfigurasi SFT.
func (c SFTConfig) Validate() error {
	if c.Epochs <= 0 {
		return fmt.Errorf("%w: epochs harus positif", errs.ErrInvalidArgument)
	}
	if c.LearningRate <= 0 {
		return fmt.Errorf("%w: learning rate harus positif", errs.ErrInvalidArgument)
	}
	if c.GradientAccumulationSteps <= 0 {
		return fmt.Errorf("%w: gradient accumulation steps harus positif", errs.ErrInvalidArgument)
	}
	if c.MaxSeqLength <= 0 {
		return fmt.Errorf("%w: max sequence length harus positif", errs.ErrInvalidArgument)
	}
	return nil
}

// SFTSample adalah satu contoh data SFT (sudah di-tokenize).
type SFTSample struct {
	// InputIDs adalah token IDs dari input (instruction + input).
	InputIDs []int64
	// TargetIDs adalah token IDs dari target (output).
	TargetIDs []int64
}

// SFTForwardFn adalah fungsi forward model untuk SFT.
// Menerima input token IDs tensor dan mengembalikan logits variable.
type SFTForwardFn func(ctx *nn.Context, inputIDs *tensor.Tensor) (*autograd.Variable, error)

// SFTTrainer adalah trainer untuk supervised fine-tuning model bahasa causal.
// Mendukung gradient accumulation, loss masking, sequence packing,
// dan resumable checkpoints.
type SFTTrainer struct {
	config     *SFTConfig
	model      nn.Module
	optimizer  optim.Optimizer
	tape       *autograd.Tape
	ctx        *nn.Context
	forwardFn  SFTForwardFn
	callback   Callback
	numBatches int64
	accumSteps int
	accumStep  int
	// accumTokens adalah total token ter-mask pada grup akumulasi berjalan,
	// dipakai sebagai penyebut weighting token yang eksak.
	accumTokens int64
}

// NewSFTTrainer membentuk SFTTrainer baru.
func NewSFTTrainer(
	config *SFTConfig,
	model nn.Module,
	optimizer optim.Optimizer,
	tape *autograd.Tape,
	ctx *nn.Context,
	forwardFn SFTForwardFn,
	callback Callback,
	numBatches int64,
) (*SFTTrainer, error) {
	if config == nil {
		return nil, fmt.Errorf("%w: config tidak boleh nil", errs.ErrInvalidArgument)
	}
	if err := config.Validate(); err != nil {
		return nil, err
	}
	if model == nil {
		return nil, fmt.Errorf("%w: model tidak boleh nil", errs.ErrInvalidArgument)
	}
	if optimizer == nil {
		return nil, fmt.Errorf("%w: optimizer tidak boleh nil", errs.ErrInvalidArgument)
	}
	if tape == nil {
		return nil, fmt.Errorf("%w: tape tidak boleh nil", errs.ErrInvalidArgument)
	}
	if ctx == nil {
		return nil, fmt.Errorf("%w: context tidak boleh nil", errs.ErrInvalidArgument)
	}
	if forwardFn == nil {
		return nil, fmt.Errorf("%w: forward function tidak boleh nil", errs.ErrInvalidArgument)
	}
	if numBatches <= 0 {
		return nil, fmt.Errorf("%w: numBatches harus positif", errs.ErrInvalidArgument)
	}
	if callback == nil {
		callback = CallbackFunc(func(ctx context.Context, hook string, args ...any) error { return nil })
	}

	return &SFTTrainer{
		config:     config,
		model:      model,
		optimizer:  optimizer,
		tape:       tape,
		ctx:        ctx,
		forwardFn:  forwardFn,
		callback:   callback,
		numBatches: numBatches,
		accumSteps: config.GradientAccumulationSteps,
		accumStep:  0,
	}, nil
}

// Train menjalankan loop pelatihan SFT untuk jumlah epoch yang dikonfigurasi.
func (t *SFTTrainer) Train(ctx context.Context, samples []SFTSample) (*TrainResult, error) {
	if t == nil {
		return nil, fmt.Errorf("%w: SFT trainer tidak boleh nil", errs.ErrInvalidArgument)
	}
	if ctx == nil {
		return nil, context.Canceled
	}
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

		for batchIndex := int64(0); batchIndex < t.numBatches; batchIndex++ {
			if err := ctx.Err(); err != nil {
				result.Error = err
				break
			}

			if err := t.callback.OnBatchStart(ctx, epoch, batchIndex); err != nil {
				return result, err
			}

			// Ambil sample untuk batch ini (sederhana: satu sample per batch)
			sample := samples[batchIndex%int64(len(samples))]

			loss, err := t.trainStep(ctx, sample)
			if err != nil {
				if cbErr := t.callback.OnBatchEnd(ctx, epoch, batchIndex, 0, err); cbErr != nil {
					return result, cbErr
				}
				result.Error = err
				epochResult.Error = err
				break
			}

			if err := t.callback.OnBatchEnd(ctx, epoch, batchIndex, loss, nil); err != nil {
				return result, err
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
