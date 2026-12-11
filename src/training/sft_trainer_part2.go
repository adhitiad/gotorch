package training

import (
	"context"
	"fmt"
	"math"

	"github.com/adhitiad/gotorch/src/dtype"
	"github.com/adhitiad/gotorch/src/errs"
	"github.com/adhitiad/gotorch/src/nn"
	"github.com/adhitiad/gotorch/src/optim"
	"github.com/adhitiad/gotorch/src/tensor"
)

// trainStep memproses satu batch: forward, hitung loss dengan masking,
// backward, dan gradient accumulation.
func (t *SFTTrainer) trainStep(ctx context.Context, sample SFTSample) (float64, error) {
	if err := ctx.Err(); err != nil {
		return 0, err
	}
	// Context baru per langkah: nn.Context meng-cache snapshot variabel
	// parameter, sehingga context yang dipakai ulang lintas langkah akan
	// memakai bobot basi setelah optimizer melangkah.
	stepCtx, err := nn.NewContext(t.tape)
	if err != nil {
		return 0, err
	}
	t.ctx = stepCtx

	// Gabungkan input_ids dan target_ids menjadi full sequence
	inputIDs := make([]int64, 0, len(sample.InputIDs)+len(sample.TargetIDs))
	inputIDs = append(inputIDs, sample.InputIDs...)
	inputIDs = append(inputIDs, sample.TargetIDs...)

	// Potong jika melebihi max sequence length
	if int64(len(inputIDs)) > int64(t.config.MaxSeqLength) {
		inputIDs = inputIDs[:t.config.MaxSeqLength]
	}

	// Buat loss mask: false untuk input_ids, true untuk target_ids
	lossMask := make([]bool, len(inputIDs))
	for i := len(sample.InputIDs); i < len(inputIDs); i++ {
		lossMask[i] = true
	}

	// Target IDs untuk loss (hanya posisi target)
	targetIDs := make([]int64, 0, len(sample.TargetIDs))
	for i := len(sample.InputIDs); i < len(inputIDs); i++ {
		targetIDs = append(targetIDs, inputIDs[i])
	}

	// Buat input tensor: shape [1, len(inputIDs)], dtype int64
	inputTensor, err := tensor.NewTensor(dtype.Int64, int64(1), int64(len(inputIDs)))
	if err != nil {
		return 0, err
	}
	if err := tensor.Write(inputTensor, inputIDs); err != nil {
		inputTensor.Close()
		return 0, err
	}

	// Buat input variable dari tensor
	inputVar, err := t.tape.NewVariable(inputTensor, false)
	if err != nil {
		inputTensor.Close()
		return 0, err
	}
	_ = inputVar

	// Forward pass melalui model
	logitsVar, err := t.forwardFn(t.ctx, inputTensor)
	if err != nil {
		inputTensor.Close()
		return 0, err
	}

	// Dapatkan nilai logits
	logitsTensor, err := logitsVar.Value()
	if err != nil {
		inputTensor.Close()
		return 0, err
	}
	logitsValues, err := tensor.Read[float32](logitsTensor)
	if err != nil {
		logitsTensor.Close()
		return 0, err
	}
	logitsMeta, err := logitsTensor.Metadata()
	logitsTensor.Close()
	if err != nil {
		return 0, err
	}
	logitsDims := logitsMeta.Shape().Dims()

	// Hitung loss dan gradient dengan masking
	loss, gradLogits, tokenCount, err := computeCrossEntropyLoss(logitsValues, logitsDims, targetIDs, lossMask)
	if err != nil {
		return 0, err
	}

	// Weighting token yang eksak dimulai di sini: seed gradien yang
	// rata-rata per token diskalakan jumlah token micro-batch ini sebelum
	// backward, sehingga tape mengakumulasi jumlah berbobot token; grup
	// dinormalisasi oleh total token tepat sebelum optimizer step.
	if t.accumSteps > 1 {
		for i := range gradLogits {
			gradLogits[i] *= float32(tokenCount)
		}
	}

	// Buat gradient tensor untuk logits
	gradTensor, err := tensor.NewTensor(dtype.Float32, logitsDims...)
	if err != nil {
		return 0, err
	}
	if err := tensor.Write(gradTensor, gradLogits); err != nil {
		gradTensor.Close()
		return 0, err
	}

	// Backward melalui computation graph dengan gradient loss eksplisit.
	if err := t.tape.BackwardWithGradient(ctx, logitsVar, gradTensor); err != nil {
		gradTensor.Close()
		return 0, err
	}
	gradTensor.Close()

	// Akumulasi penyebut weighting: total token ter-mask pada grup berjalan.
	t.accumTokens += int64(tokenCount)

	t.accumStep++
	if t.accumStep >= t.accumSteps {
		if t.accumSteps > 1 && t.accumTokens > 0 {
			if err := ScaleGradients(t.ctx, t.getParameters(), 1/float64(t.accumTokens)); err != nil {
				return 0, err
			}
		}
		// Gradient clipping jika dikonfigurasi
		if t.config.GradientClipNorm > 0 {
			clipper := NewGradientClipper(t.config.GradientClipNorm)
			params := t.getParameters()
			if _, _, err := clipper.Clip(t.ctx, params); err != nil {
				return 0, err
			}
		}

		// Optimizer step
		if err := t.optimizer.Step(t.ctx, t.getParameters()); err != nil {
			return 0, err
		}

		// Zero grad
		if err := t.tape.ZeroGrad(); err != nil {
			return 0, err
		}

		t.accumStep = 0
		t.accumTokens = 0
	}

	return loss, nil
}

// getParameters mengembalikan semua parameter model sebagai optim.Param.
func (t *SFTTrainer) getParameters() []optim.Param {
	params := make([]optim.Param, 0)
	for _, named := range t.model.Parameters() {
		params = append(params, optim.Param{Name: named.Name, Parameter: named.Parameter})
	}
	return params
}

// computeCrossEntropyLoss menghitung cross-entropy loss dengan masking.
// Mengembalikan loss value (rata-rata per token ter-mask), gradient w.r.t.
// logits (juga rata-rata per token), dan jumlah token ter-mask yang valid.
func computeCrossEntropyLoss(logits []float32, logitsDims []int64, targetIDs []int64, lossMask []bool) (float64, []float32, int, error) {
	if len(logitsDims) < 3 {
		return 0, nil, 0, fmt.Errorf("%w: cross-entropy logits rank %d, want 3 [batch, seq, vocab]", errs.ErrInvalidArgument, len(logitsDims))
	}
	batchSize := int(logitsDims[0])
	seqLen := int(logitsDims[1])
	vocabSize := int(logitsDims[2])
	if batchSize < 0 || seqLen < 0 || vocabSize <= 0 {
		return 0, nil, 0, fmt.Errorf("%w: cross-entropy logits dims %v invalid", errs.ErrInvalidArgument, logitsDims)
	}
	totalLoss := 0.0
	totalMask := 0
	gradLogits := make([]float32, len(logits))

	for b := 0; b < batchSize; b++ {
		for s := 0; s < seqLen; s++ {
			pos := b*seqLen + s
			if pos >= len(lossMask) || !lossMask[pos] {
				continue
			}
			promptLen := len(lossMask) - len(targetIDs)
			if promptLen < 0 {
				promptLen = 0
			}
			tIdx := s - promptLen
			if tIdx < 0 || tIdx >= len(targetIDs) {
				continue
			}
			targetID := targetIDs[tIdx]
			if targetID < 0 || int(targetID) >= vocabSize {
				continue
			}

			base := b*seqLen*vocabSize + s*vocabSize
			if base+vocabSize > len(logits) {
				continue
			}
			slice := logits[base : base+vocabSize]
			maxLogit := slice[0]
			for _, v := range slice {
				if v > maxLogit {
					maxLogit = v
				}
			}
			var expSum float64
			exps := make([]float32, vocabSize)
			for i, v := range slice {
				exps[i] = float32(math.Exp(float64(v - maxLogit)))
				expSum += float64(exps[i])
			}
			prob := exps[targetID] / float32(expSum)
			if prob <= 0 {
				prob = 1e-12
			}
			totalLoss += -math.Log(float64(prob))
			totalMask++
			// simpan softmax sementara; normalisasi grad dilakukan setelah totalMask diketahui
			for i := 0; i < vocabSize; i++ {
				gradLogits[base+i] = exps[i] / float32(expSum)
				if int64(i) == targetID {
					gradLogits[base+i] -= 1
				}
			}
		}
	}
	if totalMask > 0 {
		scale := float32(1.0 / float64(totalMask))
		for i := range gradLogits {
			gradLogits[i] *= scale
		}
		totalLoss /= float64(totalMask)
	}
	return totalLoss, gradLogits, totalMask, nil
}
