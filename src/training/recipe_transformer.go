package training

import (
	"context"
	"errors"
	"fmt"
	"math/rand"

	"github.com/adhitiad/gotorch/src/autograd"
	"github.com/adhitiad/gotorch/src/data"
	"github.com/adhitiad/gotorch/src/dtype"
	"github.com/adhitiad/gotorch/src/errs"
	"github.com/adhitiad/gotorch/src/nn"
	"github.com/adhitiad/gotorch/src/optim"
	"github.com/adhitiad/gotorch/src/rng"
	"github.com/adhitiad/gotorch/src/tensor"
	"github.com/adhitiad/gotorch/src/transformer"
)

// TransformerRecipe adalah resep pelatihan model bahasa dekoder-saja
// (transformer.DecoderOnlyModel) sebagai SFT: binding dataset loader ->
// []SFTSample, trainer SFTTrainer, scheduler dilangkah kait akhir epok
// resep, dan checkpoint/resume state penuh. Model wajib float32 karena
// jalur loss resep (cross-entropy manual seperti SFTTrainer) beroperasi
// pada logits float32.
type TransformerRecipe struct {
	cfg          RecipeConfig
	model        *transformer.DecoderOnlyModel
	tape         *autograd.Tape
	ctx          *nn.Context
	loader       *data.DataLoader
	sampler      data.StatefulSampler
	opt          optim.Optimizer
	sched        optim.Scheduler
	gen          *rng.Generator
	trainer      *SFTTrainer
	callback     Callback
	stopper      *earlyStopper
	bestValue    float64
	hasBest      bool
	lastResult   *TrainResult
	totalBatches int64
	stoppedEarly bool
	lastEval     *EvalResult
}

// NewTransformerRecipe membentuk resep dari konfigurasi resep, konfigurasi
// model transformer, loader data, dan sampler stateful opsional. Inisialisasi
// model selalu memakai seed RecipeConfig.
func NewTransformerRecipe(cfg RecipeConfig, modelCfg transformer.ModelConfig, loader *data.DataLoader, sampler data.StatefulSampler, callback Callback) (*TransformerRecipe, error) {
	if err := cfg.Validate(); err != nil {
		return nil, err
	}
	if loader == nil {
		return nil, fmt.Errorf("%w: nil data loader", errs.ErrInvalidArgument)
	}
	if modelCfg.DType != dtype.Float32 {
		return nil, fmt.Errorf("%w: transformer recipe requires a float32 model (got %s)", errs.ErrInvalidArgument, modelCfg.DType)
	}
	desc, ok := transformer.LookupArchitecture("decoder-only", transformer.ArchitectureVersion)
	if !ok {
		return nil, fmt.Errorf("%w: builtin decoder-only architecture not found", errs.ErrInvalidState)
	}
	modelCfg.RNG = rand.New(rand.NewSource(cfg.Seed))
	model, err := transformer.NewDecoderOnlyModel("lm", desc, modelCfg)
	if err != nil {
		return nil, err
	}
	fail := func(err error) (*TransformerRecipe, error) {
		_ = model.Close()
		return nil, err
	}

	tape := autograd.NewTape()
	if err := nn.RegisterOperations(tape); err != nil {
		_ = tape.Close()
		return fail(err)
	}
	nnCtx, err := nn.NewContext(tape)
	if err != nil {
		_ = tape.Close()
		return fail(err)
	}
	optimizer, err := cfg.BuildOptimizer()
	if err != nil {
		_ = tape.Close()
		return fail(err)
	}
	scheduler, err := cfg.BuildScheduler()
	if err != nil {
		_ = tape.Close()
		return fail(err)
	}

	recipe := &TransformerRecipe{
		cfg: cfg, model: model, tape: tape, ctx: nnCtx, loader: loader,
		sampler: sampler, opt: optimizer, sched: scheduler,
		gen: rng.New(cfg.Seed), callback: callback,
	}
	if cfg.EarlyStopping != nil || cfg.BestCheckpointPath != "" || cfg.EvalEveryEpochs > 0 {
		policy, _ := recipeTrackingPolicy(cfg.EarlyStopping)
		recipe.stopper = newEarlyStopper(policy)
	}
	return recipe, nil
}

// Model mengembalikan model transformer resep.
func (r *TransformerRecipe) Model() nn.Module {
	if r == nil {
		return nil
	}
	return r.model
}

// StoppedEarly melaporkan apakah run terakhir berhenti karena early
// stopping.
func (r *TransformerRecipe) StoppedEarly() bool {
	if r == nil {
		return false
	}
	return r.stoppedEarly
}

// LastEvalResult mengembalikan hasil evaluasi berkala terakhir, atau nil.
func (r *TransformerRecipe) LastEvalResult() *EvalResult {
	if r == nil {
		return nil
	}
	return r.lastEval
}

// Close menutup tape, model, dan optimizer milik resep.
func (r *TransformerRecipe) Close() error {
	if r == nil {
		return nil
	}
	var combined error
	combined = errors.Join(combined, r.model.Close())
	combined = errors.Join(combined, r.opt.Close())
	combined = errors.Join(combined, r.tape.Close())
	return combined
}

func (r *TransformerRecipe) buildTrainer(numBatches int64) error {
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
	forwardFn := func(ctx *nn.Context, inputIDs *tensor.Tensor) (*autograd.Variable, error) {
		variable, err := r.tape.NewVariable(inputIDs, false)
		if err != nil {
			return nil, err
		}
		return r.model.Forward(ctx, variable, nil)
	}
	hook := newEpochHookCallback(r.callback, r.onEpochEnd, func(ctx context.Context, result *TrainResult) {
		r.lastResult = result
	})
	trainer, err := NewSFTTrainer(&sftCfg, r.model, r.opt, r.tape, r.ctx, forwardFn, hook, numBatches)
	if err != nil {
		return err
	}
	r.trainer = trainer
	return nil
}

func (r *TransformerRecipe) onEpochEnd(ctx context.Context, epochResult *EpochResult) error {
	if r.sched != nil {
		if err := r.sched.Step(r.opt); err != nil {
			return err
		}
	}
	r.totalBatches += epochResult.BatchCount
	if r.stopper == nil {
		return nil
	}
	metric := epochResult.Loss
	if r.cfg.EvalEveryEpochs > 0 && epochResult.Epoch%r.cfg.EvalEveryEpochs == 0 {
		evalResult, err := r.Evaluate(ctx)
		if err != nil {
			return err
		}
		r.lastEval = evalResult
		metric = evalResult.Loss
	}
	improved, shouldStop := r.stopper.observe(metric)
	if improved {
		r.bestValue = metric
		r.hasBest = true
		if r.cfg.BestCheckpointPath != "" {
			if err := r.saveCheckpoint(r.cfg.BestCheckpointPath, int64(epochResult.Epoch)); err != nil {
				return err
			}
		}
	}
	if shouldStop {
		return fmt.Errorf("%w: epoch %d metric %g", errs.ErrEarlyStopping, epochResult.Epoch, metric)
	}
	return nil
}

// Train mengumpulkan sampel dari loader lalu menjalankan SFTTrainer.
// Early stopping dilaporkan sebagai keberhasilan dengan StoppedEarly true.
func (r *TransformerRecipe) Train(ctx context.Context) (*TrainResult, error) {
	if r == nil {
		return nil, fmt.Errorf("%w: nil transformer recipe", errs.ErrInvalidArgument)
	}
	if ctx == nil {
		return nil, context.Canceled
	}
	samples, err := CollectSFTSamples(ctx, r.loader)
	if err != nil {
		return nil, err
	}
	if len(samples) == 0 {
		return nil, fmt.Errorf("%w: transformer recipe collected no samples", errs.ErrInvalidArgument)
	}
	if r.trainer == nil {
		if err := r.buildTrainer(int64(len(samples))); err != nil {
			return nil, err
		}
	}
	r.stoppedEarly = false
	result, err := r.trainer.Train(ctx, samples)
	r.lastResult = result
	if errors.Is(err, errs.ErrEarlyStopping) {
		r.stoppedEarly = true
		return result, nil
	}
	return result, err
}

// Evaluate menjalankan evaluasi streaming pada loader resep dalam mode
// eval; loss adalah cross-entropy rata-rata berbobot token.
func (r *TransformerRecipe) Evaluate(ctx context.Context) (*EvalResult, error) {
	if r == nil {
		return nil, fmt.Errorf("%w: nil transformer recipe", errs.ErrInvalidArgument)
	}
	restoreMode := enforceModuleMode(r.model, false)
	defer restoreMode()

	step := func(ctx context.Context, batch *data.Batch) (float64, int64, error) {
		var weightedLoss float64
		var totalTokens int64
		for _, sample := range batch.Samples() {
			inputValue, ok := sample.Value("input_ids")
			if !ok {
				return 0, 0, fmt.Errorf("%w: sample has no input_ids field", errs.ErrInvalidArgument)
			}
			inputIDs, ok := inputValue.([]int64)
			if !ok {
				return 0, 0, fmt.Errorf("%w: input_ids must be []int64", errs.ErrInvalidArgument)
			}
			// Kontrak T34.1 berlabel didahulukan: labels sejajar input_ids
			// (padding di akhir dibuang lewat attention_mask bila ada).
			// Kontrak legacy input_ids/target_ids dibangun menjadi labels
			// sejajar yang sama.
			var fullSeq []int64
			var labels []int64
			if labelsValue, hasLabels := sample.Value("labels"); hasLabels && labelsValue != nil {
				allLabels, ok := labelsValue.([]int64)
				if !ok {
					return 0, 0, fmt.Errorf("%w: labels must be []int64", errs.ErrInvalidArgument)
				}
				if len(allLabels) != len(inputIDs) {
					return 0, 0, fmt.Errorf("%w: labels length %d != input_ids length %d", errs.ErrInvalidArgument, len(allLabels), len(inputIDs))
				}
				realLen := len(inputIDs)
				if attentionValue, hasAttention := sample.Value("attention_mask"); hasAttention && attentionValue != nil {
					attention, ok := attentionValue.([]int64)
					if !ok || len(attention) != len(inputIDs) {
						return 0, 0, fmt.Errorf("%w: attention_mask must be []int64 with input_ids length", errs.ErrInvalidArgument)
					}
					if !isRightPaddedAttention(attention) {
						return 0, 0, fmt.Errorf("%w: attention_mask is not right-padded (1s then 0s)", errs.ErrInvalidArgument)
					}
					realLen = 0
					for _, a := range attention {
						if a == 1 {
							realLen++
						}
					}
				} else {
					realLen = 0
					for i, label := range allLabels {
						if label != data.LabelIgnoreIndex {
							realLen = i + 1
						}
					}
				}
				fullSeq = append([]int64(nil), inputIDs[:realLen]...)
				labels = append([]int64(nil), allLabels[:realLen]...)
			} else {
				targetValue, ok := sample.Value("target_ids")
				if !ok {
					return 0, 0, fmt.Errorf("%w: sample has no target_ids field", errs.ErrInvalidArgument)
				}
				targetIDs, ok := targetValue.([]int64)
				if !ok {
					return 0, 0, fmt.Errorf("%w: target_ids must be []int64", errs.ErrInvalidArgument)
				}
				fullSeq = make([]int64, 0, len(inputIDs)+len(targetIDs))
				fullSeq = append(fullSeq, inputIDs...)
				fullSeq = append(fullSeq, targetIDs...)
				labels = make([]int64, len(fullSeq))
				for i := range labels {
					labels[i] = data.LabelIgnoreIndex
				}
				copy(labels[len(inputIDs):], targetIDs)
			}

			nnCtx, err := nn.NewContext(r.tape)
			if err != nil {
				return 0, 0, err
			}
			inputTensor, err := tensor.From[int64](fullSeq, 1, int64(len(fullSeq)))
			if err != nil {
				return 0, 0, err
			}
			inputVar, err := r.tape.NewVariable(inputTensor, false)
			_ = inputTensor.Close()
			if err != nil {
				return 0, 0, err
			}
			logitsVar, err := r.model.Forward(nnCtx, inputVar, nil)
			if err != nil {
				return 0, 0, err
			}
			logitsTensor, err := logitsVar.Value()
			if err != nil {
				return 0, 0, err
			}
			metadata, err := logitsTensor.Metadata()
			if err != nil {
				_ = logitsTensor.Close()
				return 0, 0, err
			}
			values, err := tensor.Read[float32](logitsTensor)
			_ = logitsTensor.Close()
			if err != nil {
				return 0, 0, err
			}
			loss, _, tokens, lossErr := computeCausalCrossEntropyLoss(values, metadata.Shape().Dims(), labels)
			if lossErr != nil {
				return 0, 0, lossErr
			}
			weightedLoss += loss * float64(tokens)
			totalTokens += int64(tokens)
		}
		if totalTokens == 0 {
			return 0, 0, nil
		}
		return weightedLoss / float64(totalTokens), totalTokens, nil
	}
	return EvaluateBatches(ctx, r.loader, step, nil)
}

func (r *TransformerRecipe) saveCheckpoint(path string, epoch int64) error {
	params := optim.Parameters(r.model)
	modelState, err := nn.StateDictOf(r.model)
	if err != nil {
		return err
	}
	defer modelState.Close()
	optBytes, err := r.opt.MarshalState(params)
	if err != nil {
		return err
	}
	statefulScheduler, ok := r.sched.(optim.StatefulScheduler)
	if !ok {
		return fmt.Errorf("%w: recipe scheduler does not implement StatefulScheduler", errs.ErrUnsupportedOperation)
	}
	schedBytes, err := statefulScheduler.MarshalState()
	if err != nil {
		return err
	}
	decodedSched, err := optim.DecodeSchedulerState(schedBytes)
	if err != nil {
		return err
	}
	var samplerBytes []byte
	if r.sampler != nil {
		samplerBytes, err = r.sampler.MarshalState()
		if err != nil {
			return err
		}
	}
	genState := r.gen.State()
	checkpoint := NewCheckpoint(epoch, r.totalBatches, r.opt.LearningRate(), genState.Seed, modelState)
	checkpoint.RNGDrawCount = int64(genState.DrawCount)
	checkpoint.SchedulerStep = decodedSched.Step
	checkpoint.SchedulerLR = decodedSched.CurrentLearningRate
	checkpoint.Optimizer = optBytes
	checkpoint.WithSchedulerState(schedBytes)
	if samplerBytes != nil {
		checkpoint.WithSamplerState(samplerBytes)
	}
	return checkpoint.Save(path)
}

// Checkpoint menyimpan state resep setelah run terakhir. Memerlukan Train
// yang sudah pernah berjalan agar progres terekam.
func (r *TransformerRecipe) Checkpoint(path string) error {
	if r == nil {
		return fmt.Errorf("%w: nil transformer recipe", errs.ErrInvalidArgument)
	}
	if r.lastResult == nil {
		return fmt.Errorf("%w: no training run yet", errs.ErrInvalidState)
	}
	return r.saveCheckpoint(path, int64(r.lastResult.EpochsCompleted))
}
