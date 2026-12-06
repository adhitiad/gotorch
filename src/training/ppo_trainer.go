// Package training menyediakan loop pelatihan, metrik, optimizer integration,
// checkpoint, dan training khusus untuk P8 (Training & Inference Runtime).
package training

import (
	"context"
	"fmt"
	"math"
	"time"

	"github.com/adhitiad/gotorch/src/autograd"
	"github.com/adhitiad/gotorch/src/dtype"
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
				return result, err
			}

			var sample PPOSample
			if len(samples) > 0 {
				sample = samples[int(batchIndex)%len(samples)]
			}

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

// adaptKLCoef menyesuaikan koefisien KL secara proporsional terhadap KL
// epok terukur: di atas 1.5x target koefisien naik 1.5x, di bawah
// target/1.5 koefisien turun 1.5x, selalu dijepit ke [0.001, 10]. Tanpa
// model referensi KL terukur selalu 0 sehingga koefisien hanya turun ke
// lantai; pemanggil yang memakai TargetKL harus memasang refFn.
func (t *PPOTrainer) adaptKLCoef(epochKL float64) {
	const minCoef, maxCoef = 0.001, 10.0
	switch {
	case epochKL > 1.5*t.config.TargetKL:
		t.klCoef *= 1.5
	case epochKL < t.config.TargetKL/1.5:
		t.klCoef /= 1.5
	}
	if t.klCoef < minCoef {
		t.klCoef = minCoef
	}
	if t.klCoef > maxCoef {
		t.klCoef = maxCoef
	}
}

// Metrics mengembalikan metrik kumulatif sejak awal Train terakhir:
// "kl" (rata-rata sequence log-ratio policy terhadap referensi; 0 tanpa
// model referensi), "reward", "value_loss", "policy_logprob", "kl_coef"
// (nilai adaptif saat ini), dan "steps".
func (t *PPOTrainer) Metrics() map[string]float64 {
	if t == nil {
		return map[string]float64{"kl": 0, "reward": 0, "value_loss": 0, "policy_logprob": 0, "kl_coef": 0, "steps": 0}
	}
	metrics := map[string]float64{"kl_coef": t.klCoef, "steps": float64(t.metricSteps)}
	if t.metricSteps > 0 {
		n := float64(t.metricSteps)
		metrics["kl"] = t.klSum / n
		metrics["reward"] = t.rewardSum / n
		metrics["value_loss"] = t.valueLossSum / n
		metrics["policy_logprob"] = t.logpSum / n
	}
	return metrics
}

// trainStep memproses satu sample PPO: forward policy, hitung log-prob,
// KL terhadap referensi, advantage, clipped objective, value loss,
// entropy, backward, gradient accumulation, dan optimizer step.
func (t *PPOTrainer) trainStep(ctx context.Context, sample PPOSample) (float64, error) {
	if err := ctx.Err(); err != nil {
		return 0, err
	}
	// Context baru per langkah (lihat SFTTrainer.trainStep).
	stepCtx, err := nn.NewContext(t.tape)
	if err != nil {
		return 0, err
	}
	t.ctx = stepCtx

	if len(sample.ResponseIDs) == 0 {
		return 0, fmt.Errorf("%w: ppo sample response ids must not be empty", errs.ErrInvalidArgument)
	}
	if math.IsNaN(sample.Reward) || math.IsInf(sample.Reward, 0) {
		return 0, fmt.Errorf("%w: ppo sample reward %g is not finite", errs.ErrInvalidArgument, sample.Reward)
	}

	// Gabungkan prompt dan response menjadi full sequence.
	inputIDs := make([]int64, 0, len(sample.PromptIDs)+len(sample.ResponseIDs))
	inputIDs = append(inputIDs, sample.PromptIDs...)
	inputIDs = append(inputIDs, sample.ResponseIDs...)
	if int64(len(inputIDs)) > int64(t.config.MaxSeqLength) {
		inputIDs = inputIDs[:t.config.MaxSeqLength]
	}
	promptLen := len(sample.PromptIDs)

	// Buat input tensor shape [1, len(inputIDs)], dtype int64.
	inputTensor, err := tensor.NewTensor(dtype.Int64, int64(1), int64(len(inputIDs)))
	if err != nil {
		return 0, err
	}
	if err := tensor.Write(inputTensor, inputIDs); err != nil {
		inputTensor.Close()
		return 0, err
	}

	// Forward policy untuk mendapatkan logits.
	policyLogitsVar, err := t.policyFn(t.ctx, inputTensor)
	if err != nil {
		inputTensor.Close()
		return 0, err
	}

	// Baca nilai logits policy.
	policyLogitsTensor, err := policyLogitsVar.Value()
	if err != nil {
		inputTensor.Close()
		return 0, err
	}
	policyLogits, err := tensor.Read[float32](policyLogitsTensor)
	policyLogitsMeta, errMeta := policyLogitsTensor.Metadata()
	policyLogitsTensor.Close()
	if err != nil || errMeta != nil {
		return 0, fmt.Errorf("read policy logits: %w", err)
	}
	policyDims := policyLogitsMeta.Shape().Dims()
	for _, value := range policyLogits {
		if math.IsNaN(float64(value)) || math.IsInf(float64(value), 0) {
			inputTensor.Close()
			return 0, fmt.Errorf("%w: non-finite policy logits value %g", errs.ErrNonFiniteGradient, value)
		}
	}

	// Hitung log-prob policy untuk response tokens.
	policyLogProbs, err := sequenceLogProb(policyLogits, policyDims, inputIDs, promptLen)
	if err != nil {
		inputTensor.Close()
		return 0, err
	}

	// Forward ref model untuk KL (tanpa gradien jika refFn tersedia).
	var refLogProbs float64
	if t.refFn != nil {
		refLogitsVar, err := t.refFn(t.ctx, inputTensor)
		if err != nil {
			inputTensor.Close()
			return 0, err
		}
		refLogitsTensor, err := refLogitsVar.Value()
		if err != nil {
			inputTensor.Close()
			return 0, err
		}
		refLogits, err := tensor.Read[float32](refLogitsTensor)
		refLogitsMeta, errMeta := refLogitsTensor.Metadata()
		refLogitsTensor.Close()
		if err != nil || errMeta != nil {
			return 0, fmt.Errorf("read ref logits: %w", err)
		}
		refDims := refLogitsMeta.Shape().Dims()
		for _, value := range refLogits {
			if math.IsNaN(float64(value)) || math.IsInf(float64(value), 0) {
				inputTensor.Close()
				return 0, fmt.Errorf("%w: non-finite reference logits value %g", errs.ErrNonFiniteGradient, value)
			}
		}
		refLogProbsValue, err := sequenceLogProb(refLogits, refDims, inputIDs, promptLen)
		if err != nil {
			inputTensor.Close()
			return 0, err
		}
		refLogProbs = refLogProbsValue
	}

	// KL divergence per sequence: policy - ref. Tanpa model referensi KL
	// tidak terdefinisi dan dilaporkan 0 (bukan log-prob policy mentah).
	kl := 0.0
	if t.refFn != nil {
		kl = policyLogProbs - refLogProbs
	}

	// Value prediction dari value model (jika tersedia).
	var valuePred float64
	var valueVar *autograd.Variable
	var valueDims []int64
	if t.valueFn != nil {
		vv, err := t.valueFn(t.ctx, inputTensor)
		if err != nil {
			inputTensor.Close()
			return 0, err
		}
		valueVar = vv
		valueTensor, err := valueVar.Value()
		if err != nil {
			inputTensor.Close()
			return 0, err
		}
		valueMeta, err := valueTensor.Metadata()
		if err != nil {
			valueTensor.Close()
			inputTensor.Close()
			return 0, err
		}
		valueVals, err := tensor.Read[float32](valueTensor)
		valueTensor.Close()
		if err != nil {
			inputTensor.Close()
			return 0, err
		}
		valueDims = valueMeta.Shape().Dims()
		if len(valueVals) > 0 {
			valuePred = float64(valueVals[0])
		}
		if math.IsNaN(valuePred) || math.IsInf(valuePred, 0) {
			inputTensor.Close()
			return 0, fmt.Errorf("%w: non-finite value prediction %g", errs.ErrNonFiniteGradient, valuePred)
		}
	}

	// Advantage = reward - value baseline.
	advantage := sample.Reward - valuePred

	// Rasio PPO: exp(policy_logprob - old_logprob). Dalam implementasi sederhana
	// ini, old_logprop = policy_logprop (on-policy), sehingga rasio = 1.
	// Clipped objective: min(ratio * adv, clip(ratio, 1-eps, 1+eps) * adv).
	ratio := 1.0
	clippedRatio := math.Max(1.0-t.config.ClipEpsilon, math.Min(1.0+t.config.ClipEpsilon, ratio))
	obj1 := ratio * advantage
	obj2 := clippedRatio * advantage
	policyLoss := -math.Min(obj1, obj2)

	// Value loss: (value_pred - reward)^2.
	valueLoss := 0.5 * (valuePred - sample.Reward) * (valuePred - sample.Reward)

	// Entropy bonus (aproksimasi dari softmax entropy pada logits policy).
	entropy := computePolicyEntropy(policyLogits, policyDims)

	// Total loss: policy + value_coef * value - entropy_coef * entropy + kl_coef * KL.
	totalLoss := policyLoss + t.config.ValueLossCoef*valueLoss - t.config.EntropyCoef*entropy + t.klCoef*kl

	t.klSum += kl
	t.rewardSum += sample.Reward
	t.valueLossSum += valueLoss
	t.logpSum += policyLogProbs
	t.metricSteps++
	t.epochKLSum += kl
	t.epochKLCount++

	// Buat gradient tensor untuk logits policy: d(totalLoss)/d(logits).
	// d(policyLoss)/d(logits) aproksimasi: -(advantage) * (1{target} - softmax).
	gradLogits := computePPOGrad(policyLogits, policyDims, inputIDs, promptLen, advantage, t.klCoef, t.config.EntropyCoef)
	if len(gradLogits) != len(policyLogits) {
		inputTensor.Close()
		return 0, fmt.Errorf("%w: policy gradient computation failed", errs.ErrInvalidState)
	}

	// Weighting seragam yang eksak pada seed gradien sebelum backward:
	// setiap micro-batch adalah satu sampel.
	if t.accumSteps > 1 {
		scale := float32(1.0 / float64(t.accumSteps))
		for i := range gradLogits {
			gradLogits[i] *= scale
		}
	}

	gradTensor, err := tensor.NewTensor(dtype.Float32, policyDims...)
	if err != nil {
		inputTensor.Close()
		return 0, err
	}
	if err := tensor.Write(gradTensor, gradLogits); err != nil {
		gradTensor.Close()
		inputTensor.Close()
		return 0, err
	}

	// Backward melalui computation graph.
	if err := t.tape.BackwardWithGradient(ctx, policyLogitsVar, gradTensor); err != nil {
		gradTensor.Close()
		inputTensor.Close()
		return 0, err
	}
	gradTensor.Close()
	inputTensor.Close()

	// Backward value head pada graph yang sama: loss value =
	// ValueLossCoef * 0.5*(v-r)^2 sehingga gradien terhadap output value
	// adalah coef*(v-r), diskalakan weighting akumulasi yang sama seperti
	// policy. Tanpa ini value model tidak pernah dilatih.
	if valueVar != nil && t.valueModel != nil {
		valueGradValue := t.config.ValueLossCoef * (valuePred - sample.Reward)
		if t.accumSteps > 1 {
			valueGradValue /= float64(t.accumSteps)
		}
		if err := backwardValueScalar(t.tape, ctx, valueVar, valueDims, float32(valueGradValue)); err != nil {
			return 0, err
		}
	}

	// Gradient accumulation (weighting diterapkan pada seed gradien di atas).
	t.accumStep++
	if t.accumStep >= t.accumSteps {
		if t.config.GradientClipNorm > 0 {
			clipper := NewGradientClipper(t.config.GradientClipNorm)
			params := t.getParameters()
			if _, _, err := clipper.Clip(t.ctx, params); err != nil {
				return 0, err
			}
		}
		if err := t.optimizer.Step(t.ctx, t.getParameters()); err != nil {
			return 0, err
		}
		if err := t.tape.ZeroGrad(); err != nil {
			return 0, err
		}
		t.accumStep = 0
	}

	return totalLoss, nil
}

// getParameters mengembalikan semua parameter policy model sebagai optim.Param.
func (t *PPOTrainer) getParameters() []optim.Param {
	params := make([]optim.Param, 0)
	for _, named := range t.policyModel.Parameters() {
		params = append(params, optim.Param{Name: named.Name, Parameter: named.Parameter})
	}
	if t.valueModel != nil {
		for _, named := range t.valueModel.Parameters() {
			params = append(params, optim.Param{Name: named.Name, Parameter: named.Parameter})
		}
	}
	return params
}

// backwardValueScalar menjalankan backward dengan gradien skalar pada
// elemen pertama output value (konvensi value prediction elemen [0]).
func backwardValueScalar(tape *autograd.Tape, ctx context.Context, valueVar *autograd.Variable, dims []int64, grad float32) error {
	count := int64(1)
	for _, dim := range dims {
		if dim <= 0 {
			return fmt.Errorf("%w: value dims %v invalid", errs.ErrInvalidArgument, dims)
		}
		count *= dim
	}
	values := make([]float32, count)
	values[0] = grad
	gradTensor, err := tensor.NewTensor(dtype.Float32, dims...)
	if err != nil {
		return err
	}
	if err := tensor.Write(gradTensor, values); err != nil {
		gradTensor.Close()
		return err
	}
	err = tape.BackwardWithGradient(ctx, valueVar, gradTensor)
	gradTensor.Close()
	if err != nil {
		return fmt.Errorf("value backward: %w", err)
	}
	return nil
}

// computePPOGrad menghitung gradient w.r.t. logits dari objective
// satu-pass on-policy yang dilaporkan trainStep:
//
//	J = -advantage * meanLogProb + klCoef * meanLogProb - entropyCoef * meanEntropy
//
// (rasio PPO bernilai 1 pada titik evaluasi karena policy lama adalah
// policy saat ini, sehingga clipping rasio tidak aktif dan tidak ada
// suku clamp elemen; klCoef yang adaptif dibaca pemanggil per langkah).
// Untuk setiap posisi target: d(meanLogProb)/dz_i = (1{i==target} - p_i)/n
// dan d(-meanEntropy)/dz_i = p_i*(logp_i + H_pos)/n, sehingga totalnya
// (klCoef-advantage)*(1{i==target}-p_i)/n + entropyCoef*p_i*(logp_i+H_pos)/n.
// Nilai dikembalikan nil bila bentuk logits tidak valid.
func computePPOGrad(logits []float32, dims []int64, ids []int64, promptLen int, advantage, klCoef, entropyCoef float64) []float32 {
	if len(dims) < 3 || len(logits) == 0 {
		return nil
	}
	seqLen := int(dims[len(dims)-2])
	vocabSize := int(dims[len(dims)-1])
	if seqLen <= 0 || vocabSize <= 0 {
		return nil
	}
	start := promptLen - 1
	if start < 0 {
		start = 0
	}
	end := len(ids) - 1
	if end > seqLen-1 {
		end = seqLen - 1
	}
	coef := klCoef - advantage
	grad := make([]float32, len(logits))
	var count int
	for s := start; s < end; s++ {
		target := int(ids[s+1])
		if target < 0 || target >= vocabSize {
			continue
		}
		base := s * vocabSize
		if base+vocabSize > len(logits) {
			break
		}
		slice := logits[base : base+vocabSize]
		maxLogit := slice[0]
		for _, v := range slice {
			if v > maxLogit {
				maxLogit = v
			}
		}
		var sumExp float64
		exps := make([]float64, vocabSize)
		for i, v := range slice {
			exps[i] = math.Exp(float64(v - maxLogit))
			sumExp += exps[i]
		}
		logSumExp := math.Log(sumExp)
		var posEntropy float64
		probs := make([]float64, vocabSize)
		for i := range probs {
			probs[i] = exps[i] / sumExp
			if probs[i] > 0 {
				posEntropy -= probs[i] * math.Log(probs[i])
			}
		}
		for i := 0; i < vocabSize; i++ {
			g := -probs[i]
			if i == target {
				g += 1.0
			}
			delta := coef * g
			if entropyCoef != 0 && probs[i] > 0 {
				logp := float64(slice[i]-maxLogit) - logSumExp
				delta += entropyCoef * probs[i] * (logp + posEntropy)
			}
			grad[base+i] += float32(delta)
		}
		count++
	}
	if count > 0 {
		scale := float32(1.0 / float64(count))
		for i := range grad {
			grad[i] *= scale
		}
	}
	return grad
}

// computePolicyEntropy menghitung aproksimasi entropi softmax dari logits policy.
func computePolicyEntropy(logits []float32, dims []int64) float64 {
	if len(dims) < 3 || len(logits) == 0 {
		return 0
	}
	vocabSize := int(dims[len(dims)-1])
	if vocabSize <= 0 {
		return 0
	}
	var totalEntropy float64
	var count int
	for base := 0; base < len(logits); base += vocabSize {
		if base+vocabSize > len(logits) {
			break
		}
		slice := logits[base : base+vocabSize]
		maxLogit := slice[0]
		for _, v := range slice {
			if v > maxLogit {
				maxLogit = v
			}
		}
		var sumExp float64
		exps := make([]float64, vocabSize)
		for i, v := range slice {
			exps[i] = math.Exp(float64(v - maxLogit))
			sumExp += exps[i]
		}
		var entropy float64
		for i := 0; i < vocabSize; i++ {
			p := exps[i] / sumExp
			if p > 0 {
				entropy -= p * math.Log(p)
			}
		}
		totalEntropy += entropy
		count++
	}
	if count > 0 {
		return totalEntropy / float64(count)
	}
	return 0
}
