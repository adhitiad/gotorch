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

// PPOSample adalah satu contoh data PPO: prompt, respons yang di-generate,
// dan skor reward dari reward model.
type PPOSample struct {
	PromptIDs   []int64
	ResponseIDs []int64
	Reward      float64
}

// PPOConfig mengonfigurasi PPO/RLHF trainer.
type PPOConfig struct {
	// Epochs adalah jumlah epoch pelatihan atas data rollout.
	Epochs int
	// LearningRate adalah learning rate awal untuk optimizer policy.
	LearningRate float64
	// ClipEpsilon adalah batas clipping rasio PPO (biasanya 0.2).
	ClipEpsilon float64
	// Beta adalah koefisien penalti KL terhadap model referensi.
	Beta float64
	// TargetKL adalah target KL untuk kontrol adaptif (0 berarti nonaktif).
	TargetKL float64
	// MaxSeqLength adalah panjang sequence maksimum.
	MaxSeqLength int
	// GradientAccumulationSteps adalah jumlah step sebelum optimizer step.
	GradientAccumulationSteps int
	// GradientClipNorm adalah norma clipping gradien. 0 atau negatif berarti nonaktif.
	GradientClipNorm float64
	// ValueLossCoef adalah bobot loss value function.
	ValueLossCoef float64
	// EntropyCoef adalah bobot bonus entropi untuk eksplorasi.
	EntropyCoef float64
}

// DefaultPPOConfig mengembalikan konfigurasi PPO default.
func DefaultPPOConfig() PPOConfig {
	return PPOConfig{
		Epochs:                    1,
		LearningRate:              1e-4,
		ClipEpsilon:               0.2,
		Beta:                      0.1,
		TargetKL:                  0.0,
		MaxSeqLength:              2048,
		GradientAccumulationSteps: 1,
		GradientClipNorm:          0,
		ValueLossCoef:             1.0,
		EntropyCoef:               0.0,
	}
}

// Validate memeriksa konfigurasi PPO.
func (c PPOConfig) Validate() error {
	if c.Epochs <= 0 {
		return fmt.Errorf("%w: epochs harus positif", errs.ErrInvalidArgument)
	}
	if c.LearningRate <= 0 {
		return fmt.Errorf("%w: learning rate harus positif", errs.ErrInvalidArgument)
	}
	if c.ClipEpsilon <= 0 || c.ClipEpsilon >= 1 {
		return fmt.Errorf("%w: clip epsilon harus antara 0 dan 1", errs.ErrInvalidArgument)
	}
	if c.Beta < 0 {
		return fmt.Errorf("%w: beta tidak boleh negatif", errs.ErrInvalidArgument)
	}
	if c.MaxSeqLength <= 0 {
		return fmt.Errorf("%w: max sequence length harus positif", errs.ErrInvalidArgument)
	}
	if c.GradientAccumulationSteps <= 0 {
		return fmt.Errorf("%w: gradient accumulation steps harus positif", errs.ErrInvalidArgument)
	}
	if c.ValueLossCoef < 0 {
		return fmt.Errorf("%w: value loss coef tidak boleh negatif", errs.ErrInvalidArgument)
	}
	if c.EntropyCoef < 0 {
		return fmt.Errorf("%w: entropy coef tidak boleh negatif", errs.ErrInvalidArgument)
	}
	return nil
}

// PPOForwardFn adalah fungsi forward model policy untuk PPO.
// Menerima input token IDs tensor dan mengembalikan logits variable.
type PPOForwardFn func(ctx *nn.Context, inputIDs *tensor.Tensor) (*autograd.Variable, error)

// PPOValueFn adalah fungsi forward model value untuk PPO.
// Menerima input token IDs tensor dan mengembalikan scalar value variable.
// Tanda tangan sama dengan PPOForwardFn; dipisahkan untuk kejelasan semantik.
type PPOValueFn = PPOForwardFn

// PPOTrainer adalah trainer untuk Proximal Policy Optimization (PPO/RLHF).
// Mendukung clipped objective, KL control terhadap model referensi,
// value function, dan gradient accumulation.
//
// Batasan yang disengaja (terdokumentasi, bukan diam-diam): trainer ini
// adalah satu-pass on-policy — rasio PPO selalu 1 karena policy lama sama
// dengan policy saat ini, sehingga clipping rasio tidak pernah aktif dan
// pemakaian ulang sampel selama beberapa epok adalah langkah policy-gradient
// berulang, bukan reuse PPO multi-epok. Sampel dan reward disediakan
// pemanggil (adapter lingkungan berada di luar trainer). Value model bila
// tersedia ikut dilatih lewat backward value loss pada langkah yang sama.
type PPOTrainer struct {
	config       *PPOConfig
	policyModel  nn.Module
	valueModel   nn.Module
	refModel     nn.Module
	optimizer    optim.Optimizer
	tape         *autograd.Tape
	ctx          *nn.Context
	policyFn     PPOForwardFn
	valueFn      PPOValueFn
	refFn        PPOForwardFn
	callback     Callback
	numBatches   int64
	accumSteps   int
	accumStep    int
	klCoef       float64
	klSum        float64
	rewardSum    float64
	valueLossSum float64
	logpSum      float64
	metricSteps  int64
	epochKLSum   float64
	epochKLCount int64
}

// NewPPOTrainer membentuk PPOTrainer baru.
func NewPPOTrainer(
	config *PPOConfig,
	policyModel nn.Module,
	optimizer optim.Optimizer,
	tape *autograd.Tape,
	ctx *nn.Context,
	policyFn PPOForwardFn,
	callback Callback,
	numBatches int64,
) (*PPOTrainer, error) {
	return newPPOTrainerInternal(config, policyModel, nil, nil, optimizer, tape, ctx, policyFn, nil, nil, callback, numBatches)
}

// NewPPOTrainerWithValue membentuk PPOTrainer dengan model value terpisah.
func NewPPOTrainerWithValue(
	config *PPOConfig,
	policyModel nn.Module,
	valueModel nn.Module,
	optimizer optim.Optimizer,
	tape *autograd.Tape,
	ctx *nn.Context,
	policyFn PPOForwardFn,
	valueFn PPOValueFn,
	callback Callback,
	numBatches int64,
) (*PPOTrainer, error) {
	return newPPOTrainerInternal(config, policyModel, valueModel, nil, optimizer, tape, ctx, policyFn, valueFn, nil, callback, numBatches)
}

// NewPPOTrainerWithRef membentuk PPOTrainer dengan model referensi untuk KL.
func NewPPOTrainerWithRef(
	config *PPOConfig,
	policyModel nn.Module,
	refModel nn.Module,
	optimizer optim.Optimizer,
	tape *autograd.Tape,
	ctx *nn.Context,
	policyFn PPOForwardFn,
	refFn PPOForwardFn,
	callback Callback,
	numBatches int64,
) (*PPOTrainer, error) {
	return newPPOTrainerInternal(config, policyModel, nil, refModel, optimizer, tape, ctx, policyFn, nil, refFn, callback, numBatches)
}

func newPPOTrainerInternal(
	config *PPOConfig,
	policyModel nn.Module,
	valueModel nn.Module,
	refModel nn.Module,
	optimizer optim.Optimizer,
	tape *autograd.Tape,
	ctx *nn.Context,
	policyFn PPOForwardFn,
	valueFn PPOValueFn,
	refFn PPOForwardFn,
	callback Callback,
	numBatches int64,
) (*PPOTrainer, error) {
	if config == nil {
		return nil, fmt.Errorf("%w: config tidak boleh nil", errs.ErrInvalidArgument)
	}
	if err := config.Validate(); err != nil {
		return nil, err
	}
	if policyModel == nil {
		return nil, fmt.Errorf("%w: policy model tidak boleh nil", errs.ErrInvalidArgument)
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
	if policyFn == nil {
		return nil, fmt.Errorf("%w: policy forward function tidak boleh nil", errs.ErrInvalidArgument)
	}
	if numBatches <= 0 {
		return nil, fmt.Errorf("%w: numBatches harus positif", errs.ErrInvalidArgument)
	}
	if callback == nil {
		callback = CallbackFunc(func(context.Context, string, ...any) error { return nil })
	}
	return &PPOTrainer{
		config:      config,
		policyModel: policyModel,
		valueModel:  valueModel,
		refModel:    refModel,
		optimizer:   optimizer,
		tape:        tape,
		ctx:         ctx,
		policyFn:    policyFn,
		valueFn:     valueFn,
		refFn:       refFn,
		callback:    callback,
		numBatches:  numBatches,
		accumSteps:  config.GradientAccumulationSteps,
		klCoef:      config.Beta,
	}, nil
}

// Train menjalankan loop pelatihan PPO untuk jumlah epoch yang dikonfigurasi.
func (t *PPOTrainer) Train(ctx context.Context, samples []PPOSample) (*TrainResult, error) {
	if t == nil {
		return nil, fmt.Errorf("%w: PPO trainer tidak boleh nil", errs.ErrInvalidArgument)
	}
	if ctx == nil {
		return nil, context.Canceled
	}
	if len(samples) == 0 {
		return nil, fmt.Errorf("%w: ppo requires at least one sample", errs.ErrInvalidArgument)
	}
	t.klSum = 0
	t.rewardSum = 0
	t.valueLossSum = 0
	t.logpSum = 0
	t.metricSteps = 0
	t.epochKLSum = 0
	t.epochKLCount = 0
	if t.policyModel != nil {
		t.policyModel.Train(true)
	}
	if t.valueModel != nil {
		t.valueModel.Train(true)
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
		t.epochKLSum = 0
		t.epochKLCount = 0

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

			var sample PPOSample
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

		// Kontrol KL adaptif dari KL epok terukur terhadap target.
		if t.config.TargetKL > 0 && t.epochKLCount > 0 {
			t.adaptKLCoef(t.epochKLSum / float64(t.epochKLCount))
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
