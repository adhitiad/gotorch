package training

import (
	"context"
	"fmt"
	"math"

	"github.com/adhitiad/gotorch/src/autograd"
	"github.com/adhitiad/gotorch/src/dtype"
	"github.com/adhitiad/gotorch/src/errs"
	"github.com/adhitiad/gotorch/src/nn"
	"github.com/adhitiad/gotorch/src/optim"
	"github.com/adhitiad/gotorch/src/tensor"
)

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
func (t *PPOTrainer) finishAccumulationGroup(ctx context.Context) (err error) {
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

func (t *PPOTrainer) discardAccumulation() {
	t.accumStep = 0
	_ = t.tape.ZeroGrad()
}

func (t *PPOTrainer) trainStep(ctx context.Context, sample PPOSample) (float64, error) {
	if err := ctx.Err(); err != nil {
		return 0, err
	}
	// Satu context per kelompok akumulasi (pola SFTTrainer.trainStep):
	// micro-batch dalam kelompok berbagi leaf parameter yang sama
	// sehingga gradien policy/value terakumulasi dan terbaca t.ctx di
	// akhir kelompok, bukan hanya micro-batch terakhir.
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
		return 0, fmt.Errorf("%w: ppo sequence length %d exceeds max %d", errs.ErrInvalidArgument, len(inputIDs), t.config.MaxSeqLength)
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

	// Entropy bonus atas posisi completion yang sama dengan gradien.
	entropy := computePolicyEntropy(policyLogits, policyDims, promptLen, len(inputIDs))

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
