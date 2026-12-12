package training

import (
	"context"
	"fmt"
	"math"

	"github.com/adhitiad/gotorch/src/autograd"
	"github.com/adhitiad/gotorch/src/dtype"
	"github.com/adhitiad/gotorch/src/errs"
	"github.com/adhitiad/gotorch/src/optim"
	"github.com/adhitiad/gotorch/src/tensor"
)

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

// negativeLogSigmoid menghitung -log(sigmoid(x)) = softplus(-x)
// secara stabil: untuk x sangat negatif, sigmoid(x) underflow ke
// 0 dan bentuk naif -log(sigmoid(x)) menjadi +Inf padahal nilai
// sejatinya finite (≈ -x).
func negativeLogSigmoid(x float64) float64 {
	if x >= 0 {
		return math.Log1p(math.Exp(-x))
	}
	return -x + math.Log1p(math.Exp(x))
}

func computeDPOLoss(policyChosen, policyRejected, refChosen, refRejected float64, chosenLogits, rejectedLogits *autograd.Variable, chosenDims, rejectedDims []int64, chosenIDs, rejectedIDs []int64, promptLen int, beta float64) (float64, []float32, []float32, error) {
	logRatio := beta * ((policyChosen - refChosen) - (policyRejected - refRejected))
	loss := negativeLogSigmoid(logRatio)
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
