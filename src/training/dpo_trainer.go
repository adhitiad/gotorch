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
)

// DPOSample adalah satu contoh data DPO (Direct Preference Optimization).
type DPOSample struct {
	PromptIDs   []int64
	ChosenIDs   []int64
	RejectedIDs []int64
}

// DPOSConfig mengonfigurasi DPO trainer.
type DPOSConfig struct {
	Epochs                    int
	LearningRate              float64
	Beta                      float64
	MaxSeqLength              int
	GradientAccumulationSteps int
	GradientClipNorm          float64
}

// DefaultDPOSConfig mengembalikan konfigurasi DPO default.
func DefaultDPOSConfig() DPOSConfig {
	return DPOSConfig{
		Epochs:                    1,
		LearningRate:              1e-4,
		Beta:                      0.1,
		MaxSeqLength:              2048,
		GradientAccumulationSteps: 1,
		GradientClipNorm:          0,
	}
}

// Validate memeriksa konfigurasi DPO.
func (c DPOSConfig) Validate() error {
	if c.Epochs <= 0 {
		return fmt.Errorf("%w: epochs harus positif", errs.ErrInvalidArgument)
	}
	if c.LearningRate <= 0 {
		return fmt.Errorf("%w: learning rate harus positif", errs.ErrInvalidArgument)
	}
	if c.Beta <= 0 {
		return fmt.Errorf("%w: beta harus positif", errs.ErrInvalidArgument)
	}
	if c.MaxSeqLength <= 0 {
		return fmt.Errorf("%w: max sequence length harus positif", errs.ErrInvalidArgument)
	}
	if c.GradientAccumulationSteps <= 0 {
		return fmt.Errorf("%w: gradient accumulation steps harus positif", errs.ErrInvalidArgument)
	}
	return nil
}

// validateDPOSample memeriksa kelengkapan satu sampel preferensi sebelum
// forward apa pun dijalankan.
func validateDPOSample(sample DPOSample) error {
	if len(sample.PromptIDs) == 0 {
		return fmt.Errorf("%w: prompt ids must not be empty", errs.ErrInvalidArgument)
	}
	if len(sample.ChosenIDs) == 0 {
		return fmt.Errorf("%w: chosen ids must not be empty", errs.ErrInvalidArgument)
	}
	if len(sample.RejectedIDs) == 0 {
		return fmt.Errorf("%w: rejected ids must not be empty", errs.ErrInvalidArgument)
	}
	return nil
}

// Metrics mengembalikan rata-rata metrik langkah yang selesai sejak awal
// Train terakhir: "loss", "reward_margin" (beta * selisih log-ratio chosen
// vs rejected, positif berarti policy lebih menyukai chosen), "log_ratio_mean"
// (rata-rata log(policy/ref) per sequence), dan "steps".
func (t *DPOTrainer) Metrics() map[string]float64 {
	if t == nil || t.metricSteps == 0 {
		return map[string]float64{"loss": 0, "reward_margin": 0, "log_ratio_mean": 0, "steps": 0}
	}
	n := float64(t.metricSteps)
	return map[string]float64{
		"loss":           t.lossSum / n,
		"reward_margin":  t.marginSum / n,
		"log_ratio_mean": t.logRatioSum / n,
		"steps":          n,
	}
}

// DPOTrainer adalah trainer untuk Direct Preference Optimization.
//
// Objective memakai log-probabilitas rata-rata per token completion
// (sequenceLogProb), bukan jumlah seperti formulasi klasik; konsekuensinya
// gradien per sampel ternormalisasi panjang completion. Lihat
// sequenceLogProb untuk definisi persisnya.
type DPOTrainer struct {
	config       *DPOSConfig
	policyModel  nn.Module
	refModel     nn.Module
	optimizer    optim.Optimizer
	tape         *autograd.Tape
	ctx          *nn.Context
	forwardFn    SFTForwardFn
	refForwardFn SFTForwardFn
	callback     Callback
	numBatches   int64
	accumSteps   int
	accumStep    int
	lossSum      float64
	marginSum    float64
	logRatioSum  float64
	metricSteps  int64
}

// NewDPOTrainer membentuk DPOTrainer baru.
func NewDPOTrainer(
	config *DPOSConfig,
	policyModel nn.Module,
	refModel nn.Module,
	optimizer optim.Optimizer,
	tape *autograd.Tape,
	ctx *nn.Context,
	policyForwardFn SFTForwardFn,
	refForwardFn SFTForwardFn,
	callback Callback,
	numBatches int64,
) (*DPOTrainer, error) {
	if config == nil {
		return nil, fmt.Errorf("%w: config tidak boleh nil", errs.ErrInvalidArgument)
	}
	if err := config.Validate(); err != nil {
		return nil, err
	}
	if policyModel == nil {
		return nil, fmt.Errorf("%w: policy model tidak boleh nil", errs.ErrInvalidArgument)
	}
	if refModel == nil {
		return nil, fmt.Errorf("%w: reference model tidak boleh nil", errs.ErrInvalidArgument)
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
	if policyForwardFn == nil {
		return nil, fmt.Errorf("%w: policy forward function tidak boleh nil", errs.ErrInvalidArgument)
	}
	if refForwardFn == nil {
		return nil, fmt.Errorf("%w: reference forward function tidak boleh nil", errs.ErrInvalidArgument)
	}
	if numBatches <= 0 {
		return nil, fmt.Errorf("%w: numBatches harus positif", errs.ErrInvalidArgument)
	}
	if callback == nil {
		callback = CallbackFunc(func(context.Context, string, ...any) error { return nil })
	}
	return &DPOTrainer{
		config: config, policyModel: policyModel, refModel: refModel,
		optimizer: optimizer, tape: tape, ctx: ctx,
		forwardFn: policyForwardFn, refForwardFn: refForwardFn,
		callback: callback, numBatches: numBatches,
		accumSteps: config.GradientAccumulationSteps,
	}, nil
}

// Train menjalankan loop pelatihan DPO.
func (t *DPOTrainer) Train(ctx context.Context, samples []DPOSample) (*TrainResult, error) {
	if t == nil {
		return nil, fmt.Errorf("%w: DPO trainer tidak boleh nil", errs.ErrInvalidArgument)
	}
	if ctx == nil {
		return nil, context.Canceled
	}
	if len(samples) == 0 {
		return nil, fmt.Errorf("%w: dpo requires at least one sample", errs.ErrInvalidArgument)
	}
	for i := range samples {
		if err := validateDPOSample(samples[i]); err != nil {
			return nil, fmt.Errorf("sample %d: %w", i, err)
		}
	}
	t.lossSum = 0
	t.marginSum = 0
	t.logRatioSum = 0
	t.metricSteps = 0
	if t.policyModel != nil {
		t.policyModel.Train(true)
	}
	if t.refModel != nil {
		t.refModel.Train(false)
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
				t.discardAccumulation()
				return result, err
			}
			var sample DPOSample
			if len(samples) > 0 {
				sample = samples[int(batchIndex)%len(samples)]
			}
			loss, err := t.trainStep(ctx, sample)
			if err != nil {
				if cbErr := t.callback.OnBatchEnd(ctx, epoch, batchIndex, 0, err); cbErr != nil {
					t.discardAccumulation()
					return result, cbErr
				}
				result.Error = err
				epochResult.Error = err
				// Buang kelompok akumulasi parsial agar gradien sisa
				// tidak mencemari Train berikutnya.
				t.accumStep = 0
				_ = t.tape.ZeroGrad()
				break
			}
			if err := t.callback.OnBatchEnd(ctx, epoch, batchIndex, loss, nil); err != nil {
				t.discardAccumulation()
				return result, err
			}
			epochLoss += loss
			batchCount++
		}

		// Flush kelompok akumulasi parsial di akhir epoch (pola SFT);
		// pada error/kansel kelompok dibuang tanpa optimizer step agar
		// gradien sisa tidak mencemari Train berikutnya.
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

func (t *DPOTrainer) finishAccumulationGroup(ctx context.Context) (err error) {
	if t.accumStep == 0 {
		return nil
	}
	defer func() {
		t.accumStep = 0
		if err != nil {
			_ = t.tape.ZeroGrad()
		}
	}()
	if err := ctx.Err(); err != nil {
		return err
	}
	// Gradien kelompok parsial sudah diskalakan 1/accumSteps per
	// micro-batch saat seed; skala ulang ke rata-rata aktual kelompok
	// (accumSteps/accumStep) agar langkah flush setara accum=1 seperti
	// invarian SFT, bukan melangkah dengan faktor accumStep/accumSteps.
	if t.accumSteps > 1 && t.accumStep > 0 {
		if err := ScaleGradients(t.ctx, t.getParameters(), float64(t.accumSteps)/float64(t.accumStep)); err != nil {
			return err
		}
	}
	if t.config.GradientClipNorm > 0 {
		clipper := NewGradientClipper(t.config.GradientClipNorm)
		if _, _, err := clipper.Clip(t.ctx, t.getParameters()); err != nil {
			return err
		}
	}
	if err := t.optimizer.Step(t.ctx, t.getParameters()); err != nil {
		return err
	}
	if err := t.tape.ZeroGrad(); err != nil {
		return err
	}
	return nil
}

func (t *DPOTrainer) discardAccumulation() {
	t.accumStep = 0
	_ = t.tape.ZeroGrad()
}

func (t *DPOTrainer) trainStep(ctx context.Context, sample DPOSample) (float64, error) {
	if err := ctx.Err(); err != nil {
		return 0, err
	}
	// Satu context per kelompok akumulasi (pola SFTTrainer.trainStep):
	// semua micro-batch dalam kelompok berbagi leaf parameter yang sama
	// sehingga gradiennya terakumulasi pada leaf yang sama dan terbaca
	// t.ctx di akhir kelompok. Context per micro-batch akan membuat
	// hanya micro-batch terakhir yang terbaca optimizer.
	if t.accumStep == 0 {
		if err := t.tape.ZeroGrad(); err != nil {
			return 0, err
		}
		groupCtx, err := nn.NewContext(t.tape)
		if err != nil {
			return 0, err
		}
		t.ctx = groupCtx
	}
	chosenIDs := append(append([]int64{}, sample.PromptIDs...), sample.ChosenIDs...)
	rejectedIDs := append(append([]int64{}, sample.PromptIDs...), sample.RejectedIDs...)
	if len(chosenIDs) > t.config.MaxSeqLength {
		return 0, fmt.Errorf("%w: dpo chosen sequence length %d exceeds max %d", errs.ErrInvalidArgument, len(chosenIDs), t.config.MaxSeqLength)
	}
	if len(rejectedIDs) > t.config.MaxSeqLength {
		return 0, fmt.Errorf("%w: dpo rejected sequence length %d exceeds max %d", errs.ErrInvalidArgument, len(rejectedIDs), t.config.MaxSeqLength)
	}

	policyChosenLogps, policyChosenLogits, policyChosenDims, err := t.forwardLogProbs(t.forwardFn, chosenIDs, len(sample.PromptIDs))
	if err != nil {
		return 0, fmt.Errorf("fwdPolicyChosen: %w", err)
	}
	policyRejectedLogps, policyRejectedLogits, policyRejectedDims, err := t.forwardLogProbs(t.forwardFn, rejectedIDs, len(sample.PromptIDs))
	if err != nil {
		return 0, fmt.Errorf("fwdPolicyRejected: %w", err)
	}
	refChosenLogps, _, _, err := t.forwardLogProbs(t.refForwardFn, chosenIDs, len(sample.PromptIDs))
	if err != nil {
		return 0, fmt.Errorf("fwdRefChosen: %w", err)
	}
	refRejectedLogps, _, _, err := t.forwardLogProbs(t.refForwardFn, rejectedIDs, len(sample.PromptIDs))
	if err != nil {
		return 0, fmt.Errorf("fwdRefRejected: %w", err)
	}

	loss, gradChosen, gradRejected, err := computeDPOLoss(policyChosenLogps, policyRejectedLogps, refChosenLogps, refRejectedLogps, policyChosenLogits, policyRejectedLogits, policyChosenDims, policyRejectedDims, chosenIDs, rejectedIDs, len(sample.PromptIDs), t.config.Beta)
	if err != nil {
		return 0, err
	}

	// Weighting seragam yang eksak diterapkan pada seed gradien sebelum
	// backward: setiap micro-batch adalah satu pasangan preferensi.
	if t.accumSteps > 1 {
		scale := float32(1.0 / float64(t.accumSteps))
		for i := range gradChosen {
			gradChosen[i] *= scale
		}
		for i := range gradRejected {
			gradRejected[i] *= scale
		}
	}

	if err := t.backwardWithGrad(ctx, policyChosenLogits, gradChosen, policyChosenDims); err != nil {
		return 0, fmt.Errorf("bwdChosen: %w", err)
	}
	if err := t.backwardWithGrad(ctx, policyRejectedLogits, gradRejected, policyRejectedDims); err != nil {
		return 0, fmt.Errorf("bwdRejected: %w", err)
	}
	t.lossSum += loss
	t.marginSum += t.config.Beta * ((policyChosenLogps - refChosenLogps) - (policyRejectedLogps - refRejectedLogps))
	t.logRatioSum += ((policyChosenLogps - refChosenLogps) + (policyRejectedLogps - refRejectedLogps)) / 2
	t.metricSteps++

	t.accumStep++
	if t.accumStep >= t.accumSteps {
		if t.config.GradientClipNorm > 0 {
			clipper := NewGradientClipper(t.config.GradientClipNorm)
			if _, _, err := clipper.Clip(t.ctx, t.getParameters()); err != nil {
				return 0, err
			}
		}
		if err := t.optimizer.Step(t.ctx, t.getParameters()); err != nil {
			return 0, fmt.Errorf("step: %w", err)
		}
		if err := t.tape.ZeroGrad(); err != nil {
			return 0, fmt.Errorf("zerograd: %w", err)
		}
		t.accumStep = 0
	}
	return loss, nil
}
