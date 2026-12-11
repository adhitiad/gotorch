package training

import (
	"context"
	"fmt"
	"math"

	"github.com/adhitiad/gotorch/src/autograd"
	"github.com/adhitiad/gotorch/src/data"
	"github.com/adhitiad/gotorch/src/dtype"
	"github.com/adhitiad/gotorch/src/errs"
	"github.com/adhitiad/gotorch/src/nn"
	"github.com/adhitiad/gotorch/src/optim"
	"github.com/adhitiad/gotorch/src/tensor"
)

// trainStep memproses satu sampel sebagai batch berukuran 1: forward,
// hitung loss kausal dengan masking label, backward, dan akumulasi
// gradien. Sequence yang melewati MaxSeqLength ditolak, tidak dipotong.
func (t *SFTTrainer) trainStep(ctx context.Context, sample SFTSample) (float64, error) {
	if len(sample.InputIDs) == 0 {
		return 0, fmt.Errorf("%w: input ids tidak boleh kosong", errs.ErrInvalidArgument)
	}
	if len(sample.TargetIDs) == 0 {
		return 0, fmt.Errorf("%w: target ids tidak boleh kosong", errs.ErrInvalidArgument)
	}
	if int64(len(sample.InputIDs)) > int64(t.config.MaxSeqLength) ||
		int64(len(sample.InputIDs)+len(sample.TargetIDs)) > int64(t.config.MaxSeqLength) {
		return 0, fmt.Errorf("%w: sequence length %d melebihi max %d", errs.ErrInvalidArgument, len(sample.InputIDs)+len(sample.TargetIDs), t.config.MaxSeqLength)
	}
	ids := make([]int64, 0, len(sample.InputIDs)+len(sample.TargetIDs))
	ids = append(ids, sample.InputIDs...)
	ids = append(ids, sample.TargetIDs...)
	labels := make([]int64, len(ids))
	for i := range labels {
		labels[i] = data.LabelIgnoreIndex
	}
	copy(labels[len(sample.InputIDs):], sample.TargetIDs)
	batch, err := NewSFTBatch([][]int64{ids}, [][]int64{labels}, nil)
	if err != nil {
		return 0, err
	}
	return t.trainStepBatch(ctx, batch)
}

// trainStepBatch memproses satu micro-batch berlabel: forward eager,
// loss kausal ter-mask, backward dengan seed gradien eksplisit, lalu
// clipping/optimizer sesuai konfigurasi. Tensor input adalah borrowed
// dan ditutup trainer segera setelah forward kembali.
func (t *SFTTrainer) trainStepBatch(ctx context.Context, batch SFTBatch) (float64, error) {
	if err := ctx.Err(); err != nil {
		return 0, err
	}
	if err := batch.Validate(); err != nil {
		return 0, err
	}
	if int64(batch.SeqLen) > int64(t.config.MaxSeqLength) {
		return 0, fmt.Errorf("%w: sequence length %d melebihi max %d", errs.ErrInvalidArgument, batch.SeqLen, t.config.MaxSeqLength)
	}
	// Satu context baru per kelompok akumulasi (pola yang sama dengan
	// OptimizerTrainer): semua micro-batch dalam kelompok berbagi leaf
	// variabel parameter yang sama, sehingga gradien tape terakumulasi
	// pada leaf yang sama dan dapat dibaca scale/clip/optimizer di akhir
	// kelompok. Context per micro-batch akan membuat setiap micro-batch
	// memiliki leaf sendiri dan hanya micro-batch terakhir yang terbaca.
	// Parameter tidak berubah di dalam kelompok (optimizer hanya
	// melangkah di akhir), jadi snapshot bersama tetap mutakhir.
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
	stepCtx := t.ctx

	inputTensor, err := tensor.NewTensor(dtype.Int64, int64(batch.BatchSize), int64(batch.SeqLen))
	if err != nil {
		return 0, err
	}
	if err := tensor.Write(inputTensor, batch.InputIDs); err != nil {
		inputTensor.Close()
		return 0, err
	}

	var logitsVar *autograd.Variable
	if t.batchForwardFn != nil {
		paddingMask := append([]int64(nil), batch.AttentionMask...)
		variable, ferr := t.batchForwardFn(stepCtx, inputTensor, paddingMask)
		_ = inputTensor.Close()
		if ferr != nil {
			return 0, ferr
		}
		if variable == nil {
			return 0, fmt.Errorf("%w: batch forward function mengembalikan variabel nil", errs.ErrInvalidArgument)
		}
		logitsVar = variable
	} else {
		if batch.BatchSize != 1 || hasPadding(batch.AttentionMask) {
			inputTensor.Close()
			return 0, fmt.Errorf("%w: forward function sampel tunggal tidak mendukung batch berpadding/multi-baris", errs.ErrUnsupportedOperation)
		}
		variable, ferr := t.forwardFn(stepCtx, inputTensor)
		_ = inputTensor.Close()
		if ferr != nil {
			return 0, ferr
		}
		if variable == nil {
			return 0, fmt.Errorf("%w: forward function mengembalikan variabel nil", errs.ErrInvalidArgument)
		}
		logitsVar = variable
	}

	logitsTensor, err := logitsVar.Value()
	if err != nil {
		return 0, err
	}
	metadata, err := logitsTensor.Metadata()
	if err != nil {
		logitsTensor.Close()
		return 0, err
	}
	if metadata.DType() != dtype.Float32 {
		dtypeErr := metadata.DType()
		logitsTensor.Close()
		return 0, fmt.Errorf("%w: logits dtype %s, want float32", errs.ErrUnsupportedDType, dtypeErr)
	}
	logitsDims := metadata.Shape().Dims()
	logitsValues, err := tensor.Read[float32](logitsTensor)
	logitsTensor.Close()
	if err != nil {
		return 0, err
	}

	loss, gradLogits, tokenCount, err := computeCausalCrossEntropyLoss(logitsValues, logitsDims, batch.Labels)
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

	gradTensor, err := tensor.NewTensor(dtype.Float32, logitsDims...)
	if err != nil {
		return 0, err
	}
	if err := tensor.Write(gradTensor, gradLogits); err != nil {
		gradTensor.Close()
		return 0, err
	}
	if err := t.tape.BackwardWithGradient(ctx, logitsVar, gradTensor); err != nil {
		gradTensor.Close()
		return 0, err
	}
	gradTensor.Close()

	t.accumTokens += int64(tokenCount)
	t.accumStep++
	if t.accumStep >= t.accumSteps {
		if err := t.finishAccumulationGroup(ctx); err != nil {
			return loss, err
		}
	}
	return loss, nil
}

// finishAccumulationGroup menutup satu kelompok akumulasi: verifikasi
// gradien, normalisasi token-weighted untuk kelompok multi-micro-batch,
// clipping, lalu satu optimizer step dan zero-grad. Counter kelompok
// selalu direset, termasuk saat langkah gagal; gradien sisa dibersihkan
// pada kegagalan agar tidak mencemari kelompok berikutnya. Kelompok
// kosong adalah no-op.
func (t *SFTTrainer) finishAccumulationGroup(ctx context.Context) (err error) {
	if t.accumStep == 0 {
		return nil
	}
	defer func() {
		t.accumStep = 0
		t.accumTokens = 0
		if err != nil {
			_ = t.tape.ZeroGrad()
		}
	}()
	if err := ctx.Err(); err != nil {
		return err
	}
	if err := t.requireAnyGradient(); err != nil {
		return err
	}
	if t.accumSteps > 1 && t.accumTokens > 0 {
		if err := ScaleGradients(t.ctx, t.getParameters(), 1/float64(t.accumTokens)); err != nil {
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

// discardAccumulation membuang kelompok akumulasi parsial tanpa
// optimizer step: counter direset dan gradien tape dibersihkan. Dipakai
// saat satu langkah gagal atau konteks batal di tengah kelompok, agar
// parameter tidak berubah oleh kelompok parsial dan pemanggilan Train
// berikutnya mulai dari kelompok bersih.
func (t *SFTTrainer) discardAccumulation() {
	t.accumStep = 0
	t.accumTokens = 0
	_ = t.tape.ZeroGrad()
}

// requireAnyGradient menolak forward yang terputus dari parameter:
// bila tidak ada satu pun parameter trainable yang menerima gradien,
// langkah tidak boleh dilaporkan sukses secara diam-diam.
func (t *SFTTrainer) requireAnyGradient() error {
	for _, param := range t.getParameters() {
		if param.Parameter.RequiresGrad() && t.ctx.HasGradient(param.Parameter) {
			return nil
		}
	}
	return fmt.Errorf("%w: no trainable parameter received a gradient (forward disconnected from parameters)", errs.ErrNoGradient)
}

// getParameters mengembalikan parameter pohon model diikuti
// parameter ekstra (mis. A/B LoRA) sebagai optim.Param, untuk
// scaling, clipping, dan optimizer step.
func (t *SFTTrainer) getParameters() []optim.Param {
	params := make([]optim.Param, 0, len(t.extraParams))
	for _, named := range t.model.Parameters() {
		params = append(params, optim.Param{Name: named.Name, Parameter: named.Parameter})
	}
	params = append(params, t.extraParams...)
	return params
}

// computeCausalCrossEntropyLoss menghitung cross-entropy kausal
// ter-mask atas label terbatas yang sejajar posisi dengan logits
// [batch, sequence, vocab]. Posisi target p dilatih oleh baris logit
// p-1; label LabelIgnoreIndex diabaikan. Mengembalikan loss rata-rata
// per token valid, gradien terhadap logits (juga rata-rata per token),
// dan jumlah token valid.
//
// Semua penyimpangan ditolak eksplisit: rank/dimensi salah, label di
// posisi 0 (tidak ada prediktor), label di luar vocab atau di bawah
// ignore index, logit non-finite, dan batch tanpa token valid sama
// sekali.
func computeCausalCrossEntropyLoss(logits []float32, logitsDims []int64, labels []int64) (float64, []float32, int, error) {
	if len(logitsDims) != 3 {
		return 0, nil, 0, fmt.Errorf("%w: causal cross-entropy logits rank %d, want 3 [batch, seq, vocab]", errs.ErrInvalidArgument, len(logitsDims))
	}
	batchSize := logitsDims[0]
	seqLen := logitsDims[1]
	vocabSize := logitsDims[2]
	if batchSize <= 0 || seqLen <= 0 || vocabSize <= 0 {
		return 0, nil, 0, fmt.Errorf("%w: causal cross-entropy logits dims %v invalid", errs.ErrInvalidArgument, logitsDims)
	}
	if batchSize > int64(math.MaxInt64)/seqLen || batchSize*seqLen > int64(math.MaxInt64)/vocabSize {
		return 0, nil, 0, fmt.Errorf("%w: causal cross-entropy logits dims %v overflow", errs.ErrShapeOverflow, logitsDims)
	}
	total := batchSize * seqLen * vocabSize
	if int64(len(logits)) != total {
		return 0, nil, 0, fmt.Errorf("%w: logits length %d, want %d", errs.ErrInvalidArgument, len(logits), total)
	}
	if int64(len(labels)) != batchSize*seqLen {
		return 0, nil, 0, fmt.Errorf("%w: labels length %d, want %d", errs.ErrInvalidArgument, len(labels), batchSize*seqLen)
	}
	batch := int(batchSize)
	seq := int(seqLen)
	vocab := int(vocabSize)
	gradLogits := make([]float32, len(logits))
	probs := make([]float64, vocab)
	totalLoss := 0.0
	tokenCount := 0
	for b := 0; b < batch; b++ {
		base := b * seq
		if labels[base] != data.LabelIgnoreIndex {
			if labels[base] < 0 || int64(labels[base]) >= vocabSize {
				return 0, nil, 0, fmt.Errorf("%w: label %d at [%d][0] outside vocabulary %d", errs.ErrOutOfBounds, labels[base], b, vocabSize)
			}
			return 0, nil, 0, fmt.Errorf("%w: target at [%d][0] has no causal predictor", errs.ErrInvalidArgument, b)
		}
		for p := 1; p < seq; p++ {
			label := labels[base+p]
			if label == data.LabelIgnoreIndex {
				continue
			}
			if label < 0 || label >= vocabSize {
				return 0, nil, 0, fmt.Errorf("%w: label %d at [%d][%d] outside vocabulary %d", errs.ErrOutOfBounds, label, b, p, vocabSize)
			}
			rowBase := (base + p - 1) * vocab
			slice := logits[rowBase : rowBase+vocab]
			maxLogit := slice[0]
			for _, v := range slice {
				if math.IsNaN(float64(v)) || math.IsInf(float64(v), 0) {
					return 0, nil, 0, fmt.Errorf("%w: non-finite logit at [%d][%d]", errs.ErrNonFiniteGradient, b, p-1)
				}
				if v > maxLogit {
					maxLogit = v
				}
			}
			expSum := 0.0
			for i, v := range slice {
				probs[i] = math.Exp(float64(v - maxLogit))
				expSum += probs[i]
			}
			if !(expSum > 0) || math.IsInf(expSum, 0) {
				return 0, nil, 0, fmt.Errorf("%w: non-finite softmax at [%d][%d]", errs.ErrNonFiniteGradient, b, p-1)
			}
			totalLoss += float64(maxLogit) + math.Log(expSum) - float64(slice[label])
			tokenCount++
			for i := 0; i < vocab; i++ {
				gradLogits[rowBase+i] = float32(probs[i] / expSum)
			}
			gradLogits[rowBase+int(label)]--
		}
	}
	if tokenCount == 0 {
		return 0, nil, 0, fmt.Errorf("%w: causal cross-entropy has no valid target tokens", errs.ErrInvalidArgument)
	}
	scale := float32(1.0 / float64(tokenCount))
	for i := range gradLogits {
		gradLogits[i] *= scale
	}
	return totalLoss / float64(tokenCount), gradLogits, tokenCount, nil
}
