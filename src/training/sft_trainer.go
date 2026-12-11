// Package training menyediakan loop pelatihan, metrik, optimizer integration,
// checkpoint, dan training khusus untuk P8 (Training & Inference Runtime).
package training

import (
	"context"
	"fmt"
	"sync/atomic"

	"github.com/adhitiad/gotorch/src/autograd"
	"github.com/adhitiad/gotorch/src/errs"
	"github.com/adhitiad/gotorch/src/nn"
	"github.com/adhitiad/gotorch/src/optim"
	"github.com/adhitiad/gotorch/src/tensor"
)

// SFTConfig mengonfigurasi SFT (Supervised Fine-Tuning) trainer.
type SFTConfig struct {
	// Epochs adalah jumlah epoch pelatihan.
	Epochs int
	// LearningRate adalah learning rate awal.
	LearningRate float64
	// GradientAccumulationSteps adalah jumlah step sebelum optimizer step.
	// 1 berarti tidak ada gradient accumulation.
	GradientAccumulationSteps int
	// MaxSeqLength adalah panjang sequence maksimum; sequence yang
	// melebihi batas ditolak sebelum langkah, tidak dipotong.
	MaxSeqLength int
	// GradientClipNorm adalah norma clipping gradien. 0 atau negatif berarti nonaktif.
	GradientClipNorm float64
}

// DefaultSFTConfig mengembalikan konfigurasi SFT default.
func DefaultSFTConfig() SFTConfig {
	return SFTConfig{
		Epochs:                    1,
		LearningRate:              1e-4,
		GradientAccumulationSteps: 1,
		MaxSeqLength:              2048,
		GradientClipNorm:          0,
	}
}

// Validate memeriksa konfigurasi SFT.
func (c SFTConfig) Validate() error {
	if c.Epochs <= 0 {
		return fmt.Errorf("%w: epochs harus positif", errs.ErrInvalidArgument)
	}
	if c.LearningRate <= 0 {
		return fmt.Errorf("%w: learning rate harus positif", errs.ErrInvalidArgument)
	}
	if c.GradientAccumulationSteps <= 0 {
		return fmt.Errorf("%w: gradient accumulation steps harus positif", errs.ErrInvalidArgument)
	}
	if c.MaxSeqLength <= 0 {
		return fmt.Errorf("%w: max sequence length harus positif", errs.ErrInvalidArgument)
	}
	return nil
}

// SFTSample adalah satu contoh data SFT (sudah di-tokenize).
type SFTSample struct {
	// InputIDs adalah token IDs dari input (instruction + input).
	InputIDs []int64
	// TargetIDs adalah token IDs dari target (output).
	TargetIDs []int64
}

// SFTForwardFn adalah fungsi forward model untuk SFT jalur sampel tunggal.
// Menerima input token IDs tensor [1, sequence] dan mengembalikan logits
// variable. Tensor input bersifat borrowed: hanya berlaku selama panggilan
// dan tidak boleh disimpan pemanggil.
type SFTForwardFn func(ctx *nn.Context, inputIDs *tensor.Tensor) (*autograd.Variable, error)

// SFTBatchForwardFn adalah fungsi forward model untuk SFT jalur batch.
// Menerima input token IDs tensor [batch, sequence] dan paddingMask datar
// [batch*sequence] (1 token nyata, 0 padding), lalu mengembalikan logits
// variable [batch, sequence, vocab]. Tensor input dan slice paddingMask
// bersifat borrowed: hanya berlaku selama panggilan. Jalur ini adalah
// jalur eager yang sama dengan model; tidak ada backward terkompilasi.
type SFTBatchForwardFn func(ctx *nn.Context, inputIDs *tensor.Tensor, paddingMask []int64) (*autograd.Variable, error)

// SFTTrainerOption menyesuaikan SFTTrainer pada konstruksi.
type SFTTrainerOption func(*SFTTrainer) error

// WithExtraTrainableParameters menambahkan parameter di luar pohon
// model (mis. parameter A/B LoRA pada pohon peft.Adapter) ke himpunan
// parameter yang diskala, di-clip, dan di-step trainer. Parameter
// bersifat borrowed: trainer tidak pernah menutup atau mengambil
// kepemilikan; pemilik (mis. adapter) wajib menjaganya tetap hidup
// selama trainer dipakai. Nama harus unik dan tidak boleh menunjuk
// parameter yang sama dengan parameter pohon model; pelanggaran
// ditolak konstruktor. Opsi boleh dipanggil beberapa kali dan
// himpunan digabungkan.
func WithExtraTrainableParameters(params []optim.Param) SFTTrainerOption {
	return func(t *SFTTrainer) error {
		t.extraParams = append(t.extraParams, params...)
		return nil
	}
}

// SFTTrainer adalah trainer untuk supervised fine-tuning model bahasa causal.
// Mendukung gradient accumulation dan loss masking perhatian/padding/label
// pada jalur eager. Checkpoint/resume disediakan lapisan recipe di atasnya.
//
// Parameter yang di-step adalah himpunan gabungan parameter pohon
// model dan parameter ekstra dari WithExtraTrainableParameters;
// pemakaian LoRA memakai jalur kedua ini (lihat LoadedModelRecipe
// varian adapter). Parameter model tetap termasuk walau dibekukan:
// optimizer melewati parameter tanpa gradien seperti sebelumnya.
type SFTTrainer struct {
	config         *SFTConfig
	model          nn.Module
	optimizer      optim.Optimizer
	tape           *autograd.Tape
	ctx            *nn.Context
	forwardFn      SFTForwardFn
	batchForwardFn SFTBatchForwardFn
	callback       Callback
	numBatches     int64
	extraParams    []optim.Param
	accumSteps     int
	accumStep      int
	// accumTokens adalah total token ter-mask pada grup akumulasi berjalan,
	// dipakai sebagai penyebut weighting token yang eksak.
	accumTokens int64
	// running menolak run konkuren pada trainer yang sama; field
	// akumulasi dan context kelompok tidak aman untuk pemakaian bersamaan.
	running atomic.Bool
}

// NewSFTTrainer membentuk SFTTrainer baru untuk jalur sampel tunggal
// (Train). Batch ber-padding memakai NewSFTTrainerWithBatchForward.
func NewSFTTrainer(
	config *SFTConfig,
	model nn.Module,
	optimizer optim.Optimizer,
	tape *autograd.Tape,
	ctx *nn.Context,
	forwardFn SFTForwardFn,
	callback Callback,
	numBatches int64,
	opts ...SFTTrainerOption,
) (*SFTTrainer, error) {
	return buildSFTTrainer(config, model, optimizer, tape, ctx, forwardFn, nil, callback, numBatches, opts...)
}

// NewSFTTrainerWithBatchForward membentuk SFTTrainer untuk jalur batch
// (TrainBatches). numBatches tetap wajib positif untuk keseragaman
// konstruktor; TrainBatches memakai jumlah batch yang diberikan per
// epoch, sedangkan Train (sampel tunggal) tetap memerlukan forwardFn
// pada konstruktor umumnya dan tidak dapat dipakai pada trainer ini.
func NewSFTTrainerWithBatchForward(
	config *SFTConfig,
	model nn.Module,
	optimizer optim.Optimizer,
	tape *autograd.Tape,
	ctx *nn.Context,
	forwardFn SFTBatchForwardFn,
	callback Callback,
	numBatches int64,
	opts ...SFTTrainerOption,
) (*SFTTrainer, error) {
	return buildSFTTrainer(config, model, optimizer, tape, ctx, nil, forwardFn, callback, numBatches, opts...)
}

func buildSFTTrainer(
	config *SFTConfig,
	model nn.Module,
	optimizer optim.Optimizer,
	tape *autograd.Tape,
	ctx *nn.Context,
	forwardFn SFTForwardFn,
	batchForwardFn SFTBatchForwardFn,
	callback Callback,
	numBatches int64,
	opts ...SFTTrainerOption,
) (*SFTTrainer, error) {
	if config == nil {
		return nil, fmt.Errorf("%w: config tidak boleh nil", errs.ErrInvalidArgument)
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
	if forwardFn == nil && batchForwardFn == nil {
		return nil, fmt.Errorf("%w: forward function tidak boleh nil", errs.ErrInvalidArgument)
	}
	if numBatches <= 0 {
		return nil, fmt.Errorf("%w: numBatches harus positif", errs.ErrInvalidArgument)
	}
	if callback == nil {
		callback = CallbackFunc(func(ctx context.Context, hook string, args ...any) error { return nil })
	}

	trainer := &SFTTrainer{
		config:         config,
		model:          model,
		optimizer:      optimizer,
		tape:           tape,
		ctx:            ctx,
		forwardFn:      forwardFn,
		batchForwardFn: batchForwardFn,
		callback:       callback,
		numBatches:     numBatches,
		accumSteps:     config.GradientAccumulationSteps,
		accumStep:      0,
	}
	for _, opt := range opts {
		if opt == nil {
			return nil, fmt.Errorf("%w: SFTTrainerOption tidak boleh nil", errs.ErrInvalidArgument)
		}
		if err := opt(trainer); err != nil {
			return nil, err
		}
	}
	if err := trainer.validateExtraParams(); err != nil {
		return nil, err
	}

	return trainer, nil
}

// validateExtraParams memeriksa parameter ekstra: wajib bernama,
// tidak nil, unik, dan tidak menunjuk parameter yang sama dengan
// parameter pohon model (penunjuk maupun nama).
func (t *SFTTrainer) validateExtraParams() error {
	if len(t.extraParams) == 0 {
		return nil
	}
	modelParams := make(map[*nn.Parameter]bool)
	modelNames := make(map[string]bool)
	for _, named := range t.model.Parameters() {
		modelParams[named.Parameter] = true
		modelNames[named.Name] = true
	}
	seenNames := make(map[string]bool, len(t.extraParams))
	seenParams := make(map[*nn.Parameter]bool, len(t.extraParams))
	for _, param := range t.extraParams {
		if param.Parameter == nil {
			return fmt.Errorf("%w: extra trainable parameter tidak boleh nil", errs.ErrInvalidArgument)
		}
		if param.Name == "" {
			return fmt.Errorf("%w: extra trainable parameter wajib bernama", errs.ErrInvalidArgument)
		}
		if modelParams[param.Parameter] || modelNames[param.Name] {
			return fmt.Errorf("%w: extra trainable parameter %q sudah menjadi parameter model", errs.ErrInvalidArgument, param.Name)
		}
		if seenParams[param.Parameter] || seenNames[param.Name] {
			return fmt.Errorf("%w: extra trainable parameter %q duplikat", errs.ErrInvalidArgument, param.Name)
		}
		seenParams[param.Parameter] = true
		seenNames[param.Name] = true
	}
	return nil
}
