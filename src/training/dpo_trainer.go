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
				return result, err
			}
			var sample DPOSample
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

func (t *DPOTrainer) trainStep(ctx context.Context, sample DPOSample) (float64, error) {
	if err := ctx.Err(); err != nil {
		return 0, err
	}
	// Context baru per langkah (lihat SFTTrainer.trainStep).
	stepCtx, err := nn.NewContext(t.tape)
	if err != nil {
		return 0, err
	}
	t.ctx = stepCtx
	chosenIDs := append(append([]int64{}, sample.PromptIDs...), sample.ChosenIDs...)
	rejectedIDs := append(append([]int64{}, sample.PromptIDs...), sample.RejectedIDs...)
	if len(chosenIDs) > t.config.MaxSeqLength {
		chosenIDs = chosenIDs[:t.config.MaxSeqLength]
	}
	if len(rejectedIDs) > t.config.MaxSeqLength {
		rejectedIDs = rejectedIDs[:t.config.MaxSeqLength]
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

func (t *DPOTrainer) forwardLogProbs(fn SFTForwardFn, ids []int64, promptLen int) (float64, *autograd.Variable, []int64, error) {
	inputTensor, err := tensor.NewTensor(dtype.Int64, int64(1), int64(len(ids)))
	if err != nil {
		return 0, nil, nil, err
	}
	if err := tensor.Write(inputTensor, ids); err != nil {
		inputTensor.Close()
		return 0, nil, nil, err
	}
	logitsVar, err := fn(t.ctx, inputTensor)
	inputTensor.Close()
	if err != nil {
		return 0, nil, nil, err
	}
	logitsTensor, err := logitsVar.Value()
	if err != nil {
		return 0, nil, nil, err
	}
	logitsValues, err := tensor.Read[float32](logitsTensor)
	if err != nil {
		logitsTensor.Close()
		return 0, nil, nil, err
	}
	meta, err := logitsTensor.Metadata()
	logitsTensor.Close()
	if err != nil {
		return 0, nil, nil, err
	}
	dims := meta.Shape().Dims()
	for _, value := range logitsValues {
		if math.IsNaN(float64(value)) || math.IsInf(float64(value), 0) {
			return 0, nil, nil, fmt.Errorf("%w: non-finite logits value %g", errs.ErrNonFiniteGradient, value)
		}
	}
	logps, err := sequenceLogProb(logitsValues, dims, ids, promptLen)
	if err != nil {
		return 0, nil, nil, err
	}
	return logps, logitsVar, dims, nil
}

func (t *DPOTrainer) backwardWithGrad(ctx context.Context, logitsVar *autograd.Variable, grad []float32, dims []int64) error {
	gradTensor, err := tensor.NewTensor(dtype.Float32, dims...)
	if err != nil {
		return err
	}
	if err := tensor.Write(gradTensor, grad); err != nil {
		gradTensor.Close()
		return err
	}
	err = t.tape.BackwardWithGradient(ctx, logitsVar, gradTensor)
	gradTensor.Close()
	if err != nil {
		return fmt.Errorf("backward: %w", err)
	}
	return nil
}

func (t *DPOTrainer) getParameters() []optim.Param {
	params := make([]optim.Param, 0)
	for _, named := range t.policyModel.Parameters() {
		params = append(params, optim.Param{Name: named.Name, Parameter: named.Parameter})
	}
	return params
}

// sequenceLogProb menghitung log-probabilitas rata-rata token completion
// (posisi promptLen-1 .. len(ids)-2 memprediksi ids[s+1]). Varian DPO di
// sini memakai log-probabilitas rata-rata per token, bukan jumlah seperti
// formulasi DPO klasik; keputusan ini didokumentasikan dan dipin oleh
// test finite-difference. Error dikembalikan bila bentuk logits tidak
// valid atau tidak ada token completion yang dapat dinilai, alih-alih
// diam-diam menghasilkan nol.
func sequenceLogProb(logits []float32, dims []int64, ids []int64, promptLen int) (float64, error) {
	if len(dims) < 3 {
		return 0, fmt.Errorf("%w: logits dims %v must have at least 3 dimensions", errs.ErrInvalidArgument, dims)
	}
	if len(logits) == 0 {
		return 0, fmt.Errorf("%w: empty logits", errs.ErrInvalidArgument)
	}
	seqLen := int(dims[len(dims)-2])
	vocabSize := int(dims[len(dims)-1])
	if seqLen <= 0 || vocabSize <= 0 {
		return 0, fmt.Errorf("%w: logits seq/vocab dims %d/%d invalid", errs.ErrInvalidArgument, seqLen, vocabSize)
	}
	start := promptLen - 1
	if start < 0 {
		start = 0
	}
	end := len(ids) - 1
	if end > seqLen-1 {
		end = seqLen - 1
	}
	var total float64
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
		for _, v := range slice {
			sumExp += math.Exp(float64(v - maxLogit))
		}
		logProb := float64(slice[target]-maxLogit) - math.Log(sumExp)
		total += logProb
		count++
	}
	if count == 0 {
		return 0, fmt.Errorf("%w: no valid completion tokens to score", errs.ErrInvalidArgument)
	}
	return total / float64(count), nil
}

func computeDPOLoss(policyChosen, policyRejected, refChosen, refRejected float64, chosenLogits, rejectedLogits *autograd.Variable, chosenDims, rejectedDims []int64, chosenIDs, rejectedIDs []int64, promptLen int, beta float64) (float64, []float32, []float32, error) {
	logRatio := beta * ((policyChosen - refChosen) - (policyRejected - refRejected))
	loss := -math.Log(sigmoid(logRatio))
	// dLoss/d(policyChosen)= -beta*(1-sigmoid(logRatio)), dLoss/d(policyRejected)= beta*(1-sigmoid(logRatio))
	weightChosen := -beta * (1 - sigmoid(logRatio))
	weightRejected := beta * (1 - sigmoid(logRatio))
	gradChosen, err := dpoGrad(chosenLogits, chosenDims, chosenIDs, promptLen, weightChosen)
	if err != nil {
		return 0, nil, nil, err
	}
	gradRejected, err := dpoGrad(rejectedLogits, rejectedDims, rejectedIDs, promptLen, weightRejected)
	if err != nil {
		return 0, nil, nil, err
	}
	return loss, gradChosen, gradRejected, nil
}

func dpoGrad(logitsVar *autograd.Variable, dims []int64, ids []int64, promptLen int, weight float64) ([]float32, error) {
	// Gradient terhadap logits: weight * d(mean logprob)/dlogits.
	// dlogprob_s/dz_i = 1{i==target} - softmax_i, untuk token posisi s yang diprediksi.
	if len(dims) < 3 {
		return nil, fmt.Errorf("%w: logits dims %v must have at least 3 dimensions", errs.ErrInvalidArgument, dims)
	}
	logitsTensor, err := logitsVar.Value()
	if err != nil {
		return nil, err
	}
	values, err := tensor.Read[float32](logitsTensor)
	logitsTensor.Close()
	if err != nil {
		return nil, err
	}
	seqLen := int(dims[len(dims)-2])
	vocabSize := int(dims[len(dims)-1])
	grad := make([]float32, len(values))
	start := promptLen - 1
	if start < 0 {
		start = 0
	}
	end := len(ids) - 1
	if end > seqLen-1 {
		end = seqLen - 1
	}
	var count int
	for s := start; s < end; s++ {
		target := int(ids[s+1])
		if target < 0 || target >= vocabSize {
			continue
		}
		base := s * vocabSize
		if base+vocabSize > len(values) {
			break
		}
		slice := values[base : base+vocabSize]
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
			grad[base+i] += float32(weight * g)
		}
		count++
	}
	if count > 0 {
		scale := float32(1.0 / float64(count))
		for i := range grad {
			grad[i] *= scale
		}
	}
	return grad, nil
}

func sigmoid(x float64) float64 {
	if x >= 0 {
		z := math.Exp(-x)
		return 1 / (1 + z)
	}
	z := math.Exp(x)
	return z / (1 + z)
}
