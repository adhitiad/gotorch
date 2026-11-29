// Package training menyediakan loop pelatihan, metrik, optimizer integration,
// checkpoint, dan training khusus untuk P8 (Training & Inference Runtime).
package training

import (
	"context"
	"fmt"
	"math"
	"math/rand"
	"sort"
	"time"

	"github.com/adhitiad/gotorch/src/autograd"
	"github.com/adhitiad/gotorch/src/dtype"
	"github.com/adhitiad/gotorch/src/errs"
	"github.com/adhitiad/gotorch/src/nn"
	"github.com/adhitiad/gotorch/src/optim"
	"github.com/adhitiad/gotorch/src/tensor"
)

// RewardSample adalah satu contoh data untuk reward model training.
type RewardSample struct {
	InputIDs []int64
	Score    float64
}

// RewardPair adalah pasangan sample untuk preference learning.
type RewardPair struct {
	Chosen   RewardSample
	Rejected RewardSample
}

// RewardForwarder adalah interface minimal model yang bisa menghasilkan reward.
type RewardForwarder interface {
	Forward(ctx *nn.Context, input *autograd.Variable) (*autograd.Variable, error)
}

// RewardModel adalah model yang memberikan skor reward untuk input teks.
type RewardModel struct {
	Module    *nn.ModuleBase
	model     nn.Module
	forwarder RewardForwarder
	valueHead *nn.Linear
}

// NewRewardModel membuat reward model baru.
func NewRewardModel(name string, model nn.Module, valueHeadDim int64, elementType dtype.DType, rng *rand.Rand) (*RewardModel, error) {
	if model == nil {
		return nil, fmt.Errorf("%w: model tidak boleh nil", errs.ErrInvalidArgument)
	}
	if valueHeadDim <= 0 {
		return nil, fmt.Errorf("%w: valueHeadDim harus positif", errs.ErrInvalidArgument)
	}
	base, err := nn.NewModule(name)
	if err != nil {
		return nil, err
	}
	valueHead, err := nn.NewLinear("value_head", nn.LinearConfig{
		In: valueHeadDim, Out: 1, DType: elementType, Bias: true, RNG: rng,
	})
	if err != nil {
		return nil, err
	}
	if err := base.RegisterModule(model); err != nil {
		return nil, err
	}
	if err := base.RegisterModule(valueHead); err != nil {
		return nil, err
	}
	rm := &RewardModel{Module: base, model: model, valueHead: valueHead}
	if f, ok := any(model).(RewardForwarder); ok {
		rm.forwarder = f
	}
	return rm, nil
}

// Forward memberikan reward score untuk input.
func (m *RewardModel) Forward(ctx *nn.Context, input *autograd.Variable) (*autograd.Variable, error) {
	if m == nil || ctx == nil || ctx.Tape == nil {
		return nil, errs.ErrInvalidArgument
	}
	fwd := m.forwarder
	if fwd == nil {
		if f, ok := any(m.model).(RewardForwarder); ok {
			fwd = f
		}
	}
	if fwd == nil {
		return nil, fmt.Errorf("%w: reward model base tidak terkonfigurasi", errs.ErrInvalidState)
	}
	output, err := fwd.Forward(ctx, input)
	if err != nil {
		return nil, err
	}
	if m.valueHead == nil {
		return output, nil
	}
	return m.valueHead.Forward(ctx, output)
}

// GetReward mengembalikan reward score tunggal dari input.
func (m *RewardModel) GetReward(ctx *nn.Context, input *autograd.Variable) (float64, error) {
	rewardVar, err := m.Forward(ctx, input)
	if err != nil {
		return 0, err
	}
	rewardTensor, err := rewardVar.Value()
	if err != nil {
		return 0, err
	}
	values, err := tensor.Read[float32](rewardTensor)
	if err != nil {
		return 0, err
	}
	if len(values) == 0 {
		return 0, fmt.Errorf("%w: empty reward output", errs.ErrInvalidState)
	}
	return float64(values[0]), nil
}

// Parameters mengembalikan parameter reward model.
func (m *RewardModel) Parameters() []nn.NamedParameter {
	if m == nil {
		return nil
	}
	if m.Module != nil {
		return m.Module.Parameters()
	}
	var params []nn.NamedParameter
	if m.model != nil {
		params = append(params, m.model.Parameters()...)
	}
	if m.valueHead != nil {
		params = append(params, m.valueHead.Parameters()...)
	}
	return params
}

// RewardTrainerConfig mengonfigurasi RewardTrainer.
type RewardTrainerConfig struct {
	Epochs           int
	LearningRate     float64
	GradientClipNorm float64
}

// DefaultRewardTrainerConfig mengembalikan konfigurasi default.
func DefaultRewardTrainerConfig() RewardTrainerConfig {
	return RewardTrainerConfig{Epochs: 1, LearningRate: 1e-4, GradientClipNorm: 0}
}

// Validate memeriksa konfigurasi.
func (c RewardTrainerConfig) Validate() error {
	if c.Epochs <= 0 {
		return fmt.Errorf("%w: epochs harus positif", errs.ErrInvalidArgument)
	}
	if c.LearningRate <= 0 {
		return fmt.Errorf("%w: learning rate harus positif", errs.ErrInvalidArgument)
	}
	return nil
}

// RewardTrainer melatih reward model dengan preference pairs.
type RewardTrainer struct {
	config     *RewardTrainerConfig
	model      *RewardModel
	optimizer  optim.Optimizer
	tape       *autograd.Tape
	ctx        *nn.Context
	callback   Callback
	numBatches int64
}

// NewRewardTrainer membentuk RewardTrainer baru.
func NewRewardTrainer(config *RewardTrainerConfig, model *RewardModel, optimizer optim.Optimizer, tape *autograd.Tape, ctx *nn.Context, callback Callback, numBatches int64) (*RewardTrainer, error) {
	if config == nil {
		return nil, fmt.Errorf("%w: config tidak boleh nil", errs.ErrInvalidArgument)
	}
	if config.Epochs == 0 && config.LearningRate == 0 && config.GradientClipNorm == 0 {
		d := DefaultRewardTrainerConfig()
		config = &d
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
	if numBatches <= 0 {
		return nil, fmt.Errorf("%w: numBatches harus positif", errs.ErrInvalidArgument)
	}
	if callback == nil {
		callback = CallbackFunc(func(context.Context, string, ...any) error { return nil })
	}
	return &RewardTrainer{config: config, model: model, optimizer: optimizer, tape: tape, ctx: ctx, callback: callback, numBatches: numBatches}, nil
}

// Train menjalankan loop pelatihan reward model.
func (t *RewardTrainer) Train(ctx context.Context, pairs []RewardPair) (*TrainResult, error) {
	if t == nil {
		return nil, fmt.Errorf("%w: reward trainer tidak boleh nil", errs.ErrInvalidArgument)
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
			if len(pairs) == 0 {
				if err := t.callback.OnBatchEnd(ctx, epoch, batchIndex, 0, nil); err != nil {
					return result, err
				}
				batchCount++
				continue
			}
			pair := pairs[int(batchIndex)%len(pairs)]
			loss, err := t.trainStep(ctx, pair)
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

func (t *RewardTrainer) trainStep(ctx context.Context, pair RewardPair) (float64, error) {
	if err := ctx.Err(); err != nil {
		return 0, err
	}
	chosenVar, err := t.forwardIDs(pair.Chosen.InputIDs)
	if err != nil {
		return 0, err
	}
	rejectedVar, err := t.forwardIDs(pair.Rejected.InputIDs)
	if err != nil {
		return 0, err
	}
	chosenVal, err := scalarFromVar(chosenVar)
	if err != nil {
		return 0, err
	}
	rejectedVal, err := scalarFromVar(rejectedVar)
	if err != nil {
		return 0, err
	}
	loss := computeRewardLoss(chosenVal, rejectedVal)
	gradLogit := float32((1.0 / (1.0 + math.Exp(-(chosenVal - rejectedVal)))) - 1.0)
	chosenGrad, err := tensor.NewTensor(dtype.Float32, int64(1))
	if err != nil {
		return 0, err
	}
	if err := tensor.Write(chosenGrad, []float32{gradLogit}); err != nil {
		chosenGrad.Close()
		return 0, err
	}
	rejectedGrad, err := tensor.NewTensor(dtype.Float32, int64(1))
	if err != nil {
		chosenGrad.Close()
		return 0, err
	}
	if err := tensor.Write(rejectedGrad, []float32{-gradLogit}); err != nil {
		chosenGrad.Close()
		rejectedGrad.Close()
		return 0, err
	}
	err = t.tape.BackwardWithGradient(ctx, chosenVar, chosenGrad)
	chosenGrad.Close()
	if err != nil {
		rejectedGrad.Close()
		return 0, err
	}
	err = t.tape.BackwardWithGradient(ctx, rejectedVar, rejectedGrad)
	rejectedGrad.Close()
	if err != nil {
		return 0, err
	}
	if err := t.optimizer.Step(t.ctx, t.getParameters()); err != nil {
		return 0, err
	}
	if err := t.tape.ZeroGrad(); err != nil {
		return 0, err
	}
	return loss, nil
}

func (t *RewardTrainer) forwardIDs(ids []int64) (*autograd.Variable, error) {
	inputTensor, err := tensor.NewTensor(dtype.Int64, int64(1), int64(len(ids)))
	if err != nil {
		return nil, err
	}
	if err := tensor.Write(inputTensor, ids); err != nil {
		inputTensor.Close()
		return nil, err
	}
	inputVar, err := t.tape.NewVariable(inputTensor, false)
	inputTensor.Close()
	if err != nil {
		return nil, err
	}
	return t.model.Forward(t.ctx, inputVar)
}

func (t *RewardTrainer) getParameters() []optim.Param {
	params := make([]optim.Param, 0)
	for _, named := range t.model.Parameters() {
		params = append(params, optim.Param{Name: named.Name, Parameter: named.Parameter})
	}
	return params
}

// EvaluateReward mengevaluasi akurasi preference reward model pada pasangan data.
func (t *RewardTrainer) EvaluateReward(ctx context.Context, pairs []RewardPair) (float64, error) {
	if t == nil {
		return 0, fmt.Errorf("%w: reward trainer tidak boleh nil", errs.ErrInvalidArgument)
	}
	if ctx == nil {
		return 0, context.Canceled
	}
	if len(pairs) == 0 {
		return 0, nil
	}
	correct := 0
	for _, p := range pairs {
		if err := ctx.Err(); err != nil {
			return 0, err
		}
		// Gunakan skor eksplisit jika tersedia; jika tidak, evaluasi model.
		chosenScore := p.Chosen.Score
		rejectedScore := p.Rejected.Score
		if t.model != nil && (t.model.forwarder != nil || t.model.model != nil) {
			if cv, err := t.forwardIDs(p.Chosen.InputIDs); err == nil {
				if v, e := scalarFromVar(cv); e == nil {
					chosenScore = v
				}
			}
			if rv, err := t.forwardIDs(p.Rejected.InputIDs); err == nil {
				if v, e := scalarFromVar(rv); e == nil {
					rejectedScore = v
				}
			}
		}
		if chosenScore > rejectedScore {
			correct++
		}
	}
	return float64(correct) / float64(len(pairs)), nil
}

func scalarFromVar(v *autograd.Variable) (float64, error) {
	t, err := v.Value()
	if err != nil {
		return 0, err
	}
	vals, err := tensor.Read[float32](t)
	if err != nil {
		return 0, err
	}
	if len(vals) == 0 {
		return 0, fmt.Errorf("%w: empty scalar", errs.ErrInvalidState)
	}
	return float64(vals[0]), nil
}

func setScalarGrad(v *autograd.Variable, g float32) error {
	grad, err := tensor.NewTensor(dtype.Float32, int64(1))
	if err != nil {
		return err
	}
	if err := tensor.Write(grad, []float32{g}); err != nil {
		grad.Close()
		return err
	}
	if err := v.SetGrad(grad); err != nil {
		grad.Close()
		return err
	}
	return nil
}

func computeRewardLoss(chosenReward float64, rejectedReward float64) float64 {
	logit := chosenReward - rejectedReward
	return -math.Log(1.0 / (1.0 + math.Exp(-logit)))
}

func sortRewardSamples(samples []RewardSample) []RewardSample {
	sorted := make([]RewardSample, len(samples))
	copy(sorted, samples)
	sort.Slice(sorted, func(i, j int) bool { return sorted[i].Score > sorted[j].Score })
	return sorted
}

func filterLowScoreSamples(samples []RewardSample, threshold float64) []RewardSample {
	filtered := make([]RewardSample, 0, len(samples))
	for _, s := range samples {
		if s.Score >= threshold {
			filtered = append(filtered, s)
		}
	}
	return filtered
}

func balanceRewardSamples(chosen []RewardSample, rejected []RewardSample) []RewardPair {
	minLen := len(chosen)
	if len(rejected) < minLen {
		minLen = len(rejected)
	}
	pairs := make([]RewardPair, minLen)
	for i := 0; i < minLen; i++ {
		pairs[i] = RewardPair{Chosen: chosen[i], Rejected: rejected[i]}
	}
	return pairs
}
