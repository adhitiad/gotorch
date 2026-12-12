package training

import (
	"context"
	"fmt"
	"math"
	"sort"

	"github.com/adhitiad/gotorch/src/autograd"
	"github.com/adhitiad/gotorch/src/dtype"
	"github.com/adhitiad/gotorch/src/errs"
	"github.com/adhitiad/gotorch/src/nn"
	"github.com/adhitiad/gotorch/src/optim"
	"github.com/adhitiad/gotorch/src/tensor"
)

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
	stepCtx, err := nn.NewContext(t.tape)
	if err != nil {
		return 0, err
	}
	t.ctx = stepCtx
	correct := 0
	for _, p := range pairs {
		if err := ctx.Err(); err != nil {
			return 0, err
		}
		// Bila model reward terkonfigurasi, skor selalu berasal dari model dan
		// error forward diekspos apa adanya (tidak ada fallback diam-diam ke
		// skor eksplisit pasangan). Skor eksplisit hanya dipakai tanpa model.
		chosenScore := p.Chosen.Score
		rejectedScore := p.Rejected.Score
		if t.model != nil && (t.model.forwarder != nil || t.model.model != nil) {
			cv, err := t.forwardIDs(p.Chosen.InputIDs)
			if err != nil {
				return 0, err
			}
			chosenScore, err = scalarFromVar(cv)
			if err != nil {
				return 0, err
			}
			rv, err := t.forwardIDs(p.Rejected.InputIDs)
			if err != nil {
				return 0, err
			}
			rejectedScore, err = scalarFromVar(rv)
			if err != nil {
				return 0, err
			}
		}
		if chosenScore > rejectedScore {
			correct++
		}
	}
	return float64(correct) / float64(len(pairs)), nil
}

// scalarGradTensor membentuk tensor gradien berbentuk sama dengan output
// variabel, dengan grad hanya pada elemen pertama (konvensi skor skalar
// elemen [0] yang dipakai reward model).
func scalarGradTensor(v *autograd.Variable, grad float32) (*tensor.Tensor, error) {
	value, err := v.Value()
	if err != nil {
		return nil, err
	}
	metadata, err := value.Metadata()
	_ = value.Close()
	if err != nil {
		return nil, err
	}
	dims := metadata.Shape().Dims()
	count := int64(1)
	for _, dim := range dims {
		if dim <= 0 {
			return nil, fmt.Errorf("%w: invalid reward output dims %v", errs.ErrInvalidArgument, dims)
		}
		count *= dim
	}
	values := make([]float32, count)
	values[0] = grad
	if metadata.DType() == dtype.Float64 {
		fvalues := make([]float64, count)
		for i, v := range values {
			fvalues[i] = float64(v)
		}
		return tensor.From(fvalues, dims...)
	}
	return tensor.From(values, dims...)
}

func scalarFromVar(v *autograd.Variable) (float64, error) {
	t, err := v.Value()
	if err != nil {
		return 0, err
	}
	defer t.Close()
	meta, err := t.Metadata()
	if err != nil {
		return 0, err
	}
	if meta.DType() == dtype.Float64 {
		vals, err := tensor.Read[float64](t)
		if err != nil {
			return 0, err
		}
		if len(vals) == 0 {
			return 0, fmt.Errorf("%w: empty scalar", errs.ErrInvalidState)
		}
		return vals[0], nil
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

// computeRewardLoss adalah negative log-likelihood Bradley-Terry
// -log(sigmoid(chosen-rejected)), dihitung dalam bentuk softplus yang
// stabil untuk logit ekstrem (tanpa overflow exp).
func computeRewardLoss(chosenReward float64, rejectedReward float64) float64 {
	logit := chosenReward - rejectedReward
	if logit >= 0 {
		return math.Log1p(math.Exp(-logit))
	}
	return -logit + math.Log1p(math.Exp(logit))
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
