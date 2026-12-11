package training

import (
	"context"
	"errors"
	"fmt"
	"io"
	"strings"

	"github.com/adhitiad/gotorch/src/autograd"
	"github.com/adhitiad/gotorch/src/data"
	"github.com/adhitiad/gotorch/src/dtype"
	"github.com/adhitiad/gotorch/src/errs"
	"github.com/adhitiad/gotorch/src/nn"
	"github.com/adhitiad/gotorch/src/optim"
	"github.com/adhitiad/gotorch/src/peft"
	"github.com/adhitiad/gotorch/src/rng"
	"github.com/adhitiad/gotorch/src/tensor"
	"github.com/adhitiad/gotorch/src/transformer"
)

// LoadedModelIdentity adalah identitas deklaratif model dan tokenizer
// untuk binding model hasil load. SourceRevision adalah revisi sumber
// checkpoint (mis. ringkasan interop), TokenizerRevision mengidentifikasi
// tokenizer yang dipakai collate, dan TemplateVersion mengidentifikasi
// template chat (boleh kosong untuk rendering legacy).
type LoadedModelIdentity struct {
	SourceRevision    string
	TokenizerRevision string
	TemplateVersion   string
}

// LoadedModelRecipe adalah resep SFT untuk DecoderOnlyModel yang sudah
// terakit (mis. hasil LoadExecutableHuggingFaceCheckpoint TASK_32 di
// paket interop). Recipe ini tidak mengimpor interop (interop sudah
// mengimpor training); pemanggil menyerahkan model, tokenizer, loader
// berlabel, dan identitas secara eksplisit.
//
// Ownership: model dan tokenizer bersifat borrowed — recipe tidak pernah
// menutupnya; pemanggil tetap pemilik dan wajib menutup setelah recipe
// tidak lagi dipakai. Tape, optimizer, dan scheduler dibuat dan ditutup
// oleh recipe. Forward/backward memakai jalur eager model yang sama
// dengan training biasa; tidak ada backward terkompilasi yang diklaim.
type LoadedModelRecipe struct {
	cfg   RecipeConfig
	model *transformer.DecoderOnlyModel
	// adapter adalah adapter LoRA borrowed pada varian
	// NewLoadedModelRecipeWithAdapter; nil pada recipe biasa.
	// Recipe tidak pernah menutup adapter; pemanggil menjaganya
	// tetap hidup dan tidak mengubah status merge/enabled-nya
	// selama recipe dipakai.
	adapter      *peft.Adapter
	tokenizer    data.Tokenizer
	identity     LoadedModelIdentity
	tape         *autograd.Tape
	ctx          *nn.Context
	loader       *data.DataLoader
	sampler      data.StatefulSampler
	opt          optim.Optimizer
	sched        optim.Scheduler
	gen          *rng.Generator
	trainer      *SFTTrainer
	callback     Callback
	lastResult   *TrainResult
	totalBatches int64
}

// NewLoadedModelRecipe membentuk resep dari model yang sudah terakit.
// Model wajib bertipe efektif float32 dengan LM head dense bertenaga
// parameter (bukan packed forward-only) dan embedding dense; kosakata
// tokenizer harus sama dengan kosakata model. Loader wajib menghasilkan
// batch berfield input_ids/labels/attention_mask ala collate T34.1.
func NewLoadedModelRecipe(cfg RecipeConfig, model *transformer.DecoderOnlyModel, tokenizer data.Tokenizer, loader *data.DataLoader, sampler data.StatefulSampler, identity LoadedModelIdentity, callback Callback) (*LoadedModelRecipe, error) {
	if err := cfg.Validate(); err != nil {
		return nil, err
	}
	if model == nil {
		return nil, fmt.Errorf("%w: nil loaded model", errs.ErrInvalidArgument)
	}
	if tokenizer == nil {
		return nil, fmt.Errorf("%w: nil tokenizer", errs.ErrInvalidArgument)
	}
	if loader == nil {
		return nil, fmt.Errorf("%w: nil data loader", errs.ErrInvalidArgument)
	}
	if strings.TrimSpace(identity.SourceRevision) == "" {
		return nil, fmt.Errorf("%w: source revision is required", errs.ErrInvalidArgument)
	}
	if strings.TrimSpace(identity.TokenizerRevision) == "" {
		return nil, fmt.Errorf("%w: tokenizer revision is required", errs.ErrInvalidArgument)
	}
	resolved := model.ResolvedConfig()
	effectiveDType := resolved.DType
	if effectiveDType == dtype.Invalid {
		effectiveDType = dtype.Float64
	}
	if effectiveDType != dtype.Float32 {
		return nil, fmt.Errorf("%w: loaded model recipe requires a float32 model (got %s)", errs.ErrUnsupportedDType, effectiveDType)
	}
	if resolved.VocabularySize != tokenizer.VocabSize() {
		return nil, fmt.Errorf("%w: model vocabulary %d != tokenizer vocabulary %d", errs.ErrIncompatibleTokenizer, resolved.VocabularySize, tokenizer.VocabSize())
	}
	if model.Head == nil {
		return nil, fmt.Errorf("%w: model has no LM head for causal training", errs.ErrUnsupportedOperation)
	}
	if model.Head.WeightParameter() == nil {
		return nil, fmt.Errorf("%w: packed LM head is forward-only and cannot receive training gradients", errs.ErrUnsupportedOperation)
	}
	if _, ok := model.ParameterNameMap()["embedding.weight"]; !ok {
		return nil, fmt.Errorf("%w: model has no dense embedding parameter (packed embedding is not trainable here)", errs.ErrUnsupportedOperation)
	}

	tape := autograd.NewTape()
	fail := func(err error) (*LoadedModelRecipe, error) {
		_ = tape.Close()
		return nil, err
	}
	if err := nn.RegisterOperations(tape); err != nil {
		return fail(err)
	}
	nnCtx, err := nn.NewContext(tape)
	if err != nil {
		return fail(err)
	}
	optimizer, err := cfg.BuildOptimizer()
	if err != nil {
		return fail(err)
	}
	scheduler, err := cfg.BuildScheduler()
	if err != nil {
		_ = optimizer.Close()
		return fail(err)
	}
	return &LoadedModelRecipe{
		cfg: cfg, model: model, tokenizer: tokenizer, identity: identity,
		tape: tape, ctx: nnCtx, loader: loader, sampler: sampler,
		opt: optimizer, sched: scheduler, gen: rng.New(cfg.Seed), callback: callback,
	}, nil
}

// Close menutup tape dan optimizer milik recipe. Model dan tokenizer
// borrowed tidak ditutup.
func (r *LoadedModelRecipe) Close() error {
	if r == nil {
		return nil
	}
	var combined error
	combined = errors.Join(combined, r.opt.Close())
	combined = errors.Join(combined, r.tape.Close())
	return combined
}

func (r *LoadedModelRecipe) buildTrainer(numBatches int64) error {
	resolved := r.model.ResolvedConfig()
	maxSeq := int(resolved.MaxSeqLen)
	if maxSeq <= 0 {
		maxSeq = 2048
	}
	sftCfg := SFTConfig{
		Epochs:                    r.cfg.Epochs,
		LearningRate:              r.cfg.LearningRate,
		GradientAccumulationSteps: r.cfg.GradientAccumulationSteps,
		MaxSeqLength:              maxSeq,
		GradientClipNorm:          r.cfg.GradientClipNorm,
	}
	forwardFn := func(ctx *nn.Context, inputIDs *tensor.Tensor, paddingMask []int64) (*autograd.Variable, error) {
		variable, err := r.tape.NewVariable(inputIDs, false)
		if err != nil {
			return nil, err
		}
		return r.model.Forward(ctx, variable, paddingMask)
	}
	hook := newEpochHookCallback(r.callback, r.onEpochEnd, func(ctx context.Context, result *TrainResult) {
		r.lastResult = result
	})
	var trainerOpts []SFTTrainerOption
	if r.adapter != nil {
		params, perr := r.adapterParams()
		if perr != nil {
			return perr
		}
		trainerOpts = append(trainerOpts, WithExtraTrainableParameters(params))
	}
	trainer, err := NewSFTTrainerWithBatchForward(&sftCfg, r.model, r.opt, r.tape, r.ctx, forwardFn, hook, numBatches, trainerOpts...)
	if err != nil {
		return err
	}
	r.trainer = trainer
	return nil
}

func (r *LoadedModelRecipe) onEpochEnd(ctx context.Context, epochResult *EpochResult) error {
	if r.sched != nil {
		if err := r.sched.Step(r.opt); err != nil {
			return err
		}
	}
	r.totalBatches += epochResult.BatchCount
	return nil
}

// collectBatches membaca seluruh loader satu lintasan dan mengubahnya
// menjadi SFTBatch tervalidasi per batch collate.
func (r *LoadedModelRecipe) collectBatches(ctx context.Context) ([]SFTBatch, error) {
	iterator, err := r.loader.Iterate(ctx)
	if err != nil {
		return nil, err
	}
	defer func() { _ = iterator.Close() }()
	var batches []SFTBatch
	for {
		batch, err := iterator.Next(ctx)
		if errors.Is(err, io.EOF) {
			break
		}
		if err != nil {
			return nil, err
		}
		converted, err := labeledBatchFromData(batch)
		if err != nil {
			return nil, err
		}
		batches = append(batches, converted)
	}
	if len(batches) == 0 {
		return nil, fmt.Errorf("%w: loaded model recipe collected no batches", errs.ErrInvalidArgument)
	}
	return batches, nil
}

// labeledBatchFromData mengubah satu data.Batch berfield collate T34.1
// menjadi SFTBatch. Field labels wajib; attention_mask boleh absen
// (berarti semua posisi nyata).
func labeledBatchFromData(batch *data.Batch) (SFTBatch, error) {
	var idsRows, labelRows, attentionRows [][]int64
	for i, sample := range batch.Samples() {
		idsValue, ok := sample.Value("input_ids")
		if !ok {
			return SFTBatch{}, fmt.Errorf("%w: sample %d has no input_ids field", errs.ErrInvalidArgument, i)
		}
		ids, ok := idsValue.([]int64)
		if !ok {
			return SFTBatch{}, fmt.Errorf("%w: sample %d input_ids must be []int64", errs.ErrInvalidArgument, i)
		}
		labelsValue, ok := sample.Value("labels")
		if !ok || labelsValue == nil {
			return SFTBatch{}, fmt.Errorf("%w: sample %d has no labels field (loader collate must emit T34.1 labeled batches)", errs.ErrInvalidArgument, i)
		}
		labels, ok := labelsValue.([]int64)
		if !ok {
			return SFTBatch{}, fmt.Errorf("%w: sample %d labels must be []int64", errs.ErrInvalidArgument, i)
		}
		idsRows = append(idsRows, ids)
		labelRows = append(labelRows, labels)
		if attentionValue, ok := sample.Value("attention_mask"); ok && attentionValue != nil {
			attention, ok := attentionValue.([]int64)
			if !ok {
				return SFTBatch{}, fmt.Errorf("%w: sample %d attention_mask must be []int64", errs.ErrInvalidArgument, i)
			}
			attentionRows = append(attentionRows, attention)
		}
	}
	if len(attentionRows) != 0 && len(attentionRows) != len(idsRows) {
		return SFTBatch{}, fmt.Errorf("%w: inconsistent attention_mask fields across batch", errs.ErrInvalidArgument)
	}
	converted, err := NewSFTBatch(idsRows, labelRows, attentionRowsOrNil(attentionRows))
	if err != nil {
		return SFTBatch{}, err
	}
	return converted, nil
}

func attentionRowsOrNil(rows [][]int64) [][]int64 {
	if len(rows) == 0 {
		return nil
	}
	return rows
}
