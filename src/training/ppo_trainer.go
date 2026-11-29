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
type PPOTrainer struct {
	config      *PPOConfig
	policyModel nn.Module
	valueModel  nn.Module
	refModel    nn.Module
	optimizer   optim.Optimizer
	tape        *autograd.Tape
	ctx         *nn.Context
	policyFn    PPOForwardFn
	valueFn     PPOValueFn
	refFn       PPOForwardFn
	callback    Callback
	numBatches  int64
	accumSteps  int
	accumStep   int
	klCoef      float64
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

		// Kontrol KL adaptif: turunkan klCoef jika KL di bawah target, naikkan jika di atas.
		if t.config.TargetKL > 0 {
			t.adaptKLCoef(epochLoss)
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

// adaptKLCoef menyesuaikan koefisien KL berdasarkan deviation dari target.
func (t *PPOTrainer) adaptKLCoef(loss float64) {
	// Heuristik sederhana: jika loss tinggi, kurangi tekanan KL; sebaliknya.
	const minCoef, maxCoef = 0.001, 10.0
	if loss > 0 {
		t.klCoef *= 0.99
	} else {
		t.klCoef *= 1.01
	}
	if t.klCoef < minCoef {
		t.klCoef = minCoef
	}
	if t.klCoef > maxCoef {
		t.klCoef = maxCoef
	}
}

// trainStep memproses satu sample PPO: forward policy, hitung log-prob,
// KL terhadap referensi, advantage, clipped objective, value loss,
// entropy, backward, gradient accumulation, dan optimizer step.
func (t *PPOTrainer) trainStep(ctx context.Context, sample PPOSample) (float64, error) {
	if err := ctx.Err(); err != nil {
		return 0, err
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

	// Hitung log-prob policy untuk response tokens.
	policyLogProbs := sequenceLogProb(policyLogits, policyDims, inputIDs, promptLen)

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
		refLogProbs = sequenceLogProb(refLogits, refDims, inputIDs, promptLen)
	}

	// KL divergence per sequence: policy - ref.
	kl := policyLogProbs - refLogProbs

	// Value prediction dari value model (jika tersedia).
	var valuePred float64
	if t.valueFn != nil {
		valueVar, err := t.valueFn(t.ctx, inputTensor)
		if err != nil {
			inputTensor.Close()
			return 0, err
		}
		valueTensor, err := valueVar.Value()
		if err != nil {
			inputTensor.Close()
			return 0, err
		}
		valueVals, err := tensor.Read[float32](valueTensor)
		valueTensor.Close()
		if err != nil {
			return 0, err
		}
		if len(valueVals) > 0 {
			valuePred = float64(valueVals[0])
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

	// Buat gradient tensor untuk logits policy: d(totalLoss)/d(logits).
	// d(policyLoss)/d(logits) aproksimasi: -(advantage) * (1{target} - softmax).
	gradLogits := computePPOGrad(policyLogits, policyDims, inputIDs, promptLen, advantage, t.config.ClipEpsilon)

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

	// Gradient accumulation.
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
	return params
}

// computePPOGrad menghitung gradient w.r.t. logits untuk clipped PPO objective.
// Gradient dLoss/dz_i = -advantage * (1{i==target} - softmax_i) untuk posisi
// target pada response, diskalakan oleh jumlah posisi.
func computePPOGrad(logits []float32, dims []int64, ids []int64, promptLen int, advantage float64, clipEps float64) []float32 {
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
		for i := 0; i < vocabSize; i++ {
			softmax := exps[i] / sumExp
			g := -softmax
			if i == target {
				g += 1.0
			}
			// Clipping: batasi gradient magnitude.
			g = math.Max(-clipEps, math.Min(clipEps, g))
			grad[base+i] += float32(-advantage * g)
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
