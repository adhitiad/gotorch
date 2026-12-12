package training

import (
	"context"
	"errors"
	"fmt"
	"io"
	"math/rand"

	"github.com/adhitiad/gotorch/src/autograd"
	"github.com/adhitiad/gotorch/src/data"
	"github.com/adhitiad/gotorch/src/dtype"
	"github.com/adhitiad/gotorch/src/errs"
	"github.com/adhitiad/gotorch/src/nn"
	"github.com/adhitiad/gotorch/src/optim"
	"github.com/adhitiad/gotorch/src/rng"
	"github.com/adhitiad/gotorch/src/tensor"
)

// MLPRegressor adalah resep regresi MLP deterministik di atas OptimizerTrainer:
// model Linear(inputDim->hiddenDim)+ReLU+Linear(hiddenDim->1) float64, loss
// MSE, data dari *data.DataLoader dengan field sampel "x" ([]float64
// sepanjang inputDim) dan "y" ([]float64 sepanjang 1 atau skalar float64).
// Scheduler resep dilangkah di kait akhir epok resep (bukan oleh trainer)
// agar checkpoint best-ke-epok menangkap state pasca-langkah.
type MLPRegressor struct {
	cfg       RecipeConfig
	model     *mlpSequential
	mse       *nn.MSELoss
	tape      *autograd.Tape
	loader    *data.DataLoader
	sampler   data.StatefulSampler
	opt       optim.Optimizer
	sched     optim.Scheduler
	trainer   *OptimizerTrainer
	gen       *rng.Generator
	inputDim  int64
	stopper   *earlyStopper
	bestValue float64
	hasBest   bool
	iter      *data.BatchIterator
	iterEpoch int
	lastEval  *EvalResult
	// epochBase/stepBase adalah progres kumulatif dari checkpoint
	// yang di-Restore; Checkpoint menulis base + progres run ini
	// sehingga lineage tidak hilang sesudah resume (regresi D5-1).
	epochBase int64
	stepBase  int64
}

// NewMLPRegressor membentuk resep MLP. Sampler boleh nil (checkpoint lalu
// tidak membawa state sampler). Callback pengguna boleh nil.
func NewMLPRegressor(cfg RecipeConfig, inputDim, hiddenDim int64, loader *data.DataLoader, sampler data.StatefulSampler, callback Callback) (*MLPRegressor, error) {
	if err := cfg.Validate(); err != nil {
		return nil, err
	}
	if inputDim <= 0 || hiddenDim <= 0 {
		return nil, fmt.Errorf("%w: mlp input and hidden dims must be positive", errs.ErrInvalidArgument)
	}
	if loader == nil {
		return nil, fmt.Errorf("%w: nil data loader", errs.ErrInvalidArgument)
	}
	numBatches := loader.Len()
	if numBatches <= 0 {
		return nil, fmt.Errorf("%w: data loader produces no batches", errs.ErrInvalidArgument)
	}

	tape := autograd.NewTape()
	// Modul yang sudah dibuat sebelum titik gagal wajib ditutup fail:
	// model sekuensial menutup fc1/relu/fc2 sebagai anaknya, jadi bila
	// model belum terbentuk anak-anaknya ditutup satu per satu.
	var fc1Mod, reluMod, fc2Mod, modelMod, mseMod nn.Module
	fail := func(err error) (*MLPRegressor, error) {
		if mseMod != nil {
			_ = mseMod.Close()
		}
		if modelMod != nil {
			_ = modelMod.Close()
		} else {
			if fc2Mod != nil {
				_ = fc2Mod.Close()
			}
			if reluMod != nil {
				_ = reluMod.Close()
			}
			if fc1Mod != nil {
				_ = fc1Mod.Close()
			}
		}
		_ = tape.Close()
		return nil, err
	}
	if err := nn.RegisterOperations(tape); err != nil {
		return fail(err)
	}

	initRNG := rand.New(rand.NewSource(cfg.Seed))
	fc1, err := nn.NewLinear("fc1", nn.LinearConfig{
		In: inputDim, Out: hiddenDim, DType: dtype.Float64, Bias: true, RNG: initRNG,
	})
	if err != nil {
		return fail(err)
	}
	fc1Mod = fc1
	relu, err := nn.NewReLU("relu")
	if err != nil {
		return fail(err)
	}
	reluMod = relu
	fc2, err := nn.NewLinear("fc2", nn.LinearConfig{
		In: hiddenDim, Out: 1, DType: dtype.Float64, Bias: true, RNG: initRNG,
	})
	if err != nil {
		return fail(err)
	}
	fc2Mod = fc2
	model, err := newMLPSequential("mlp", fc1, relu, fc2)
	if err != nil {
		return fail(err)
	}
	modelMod = model
	mse, err := nn.NewMSELoss("mse", nn.ReductionMean)
	if err != nil {
		return fail(err)
	}
	mseMod = mse
	optimizer, err := cfg.BuildOptimizer()
	if err != nil {
		return fail(err)
	}
	scheduler, err := cfg.BuildScheduler()
	if err != nil {
		return fail(err)
	}

	recipe := &MLPRegressor{
		cfg: cfg, model: model, mse: mse, tape: tape, loader: loader,
		sampler: sampler, opt: optimizer, sched: scheduler,
		gen: rng.New(cfg.Seed), inputDim: inputDim,
	}
	if cfg.EarlyStopping != nil || cfg.BestCheckpointPath != "" || cfg.EvalEveryEpochs > 0 {
		policy, _ := recipeTrackingPolicy(cfg.EarlyStopping)
		recipe.stopper = newEarlyStopper(policy)
	}

	opts := []OptimizerTrainerOption{
		WithGradientAccumulationSteps(cfg.GradientAccumulationSteps),
		WithGradientClipValue(cfg.GradientClipValue),
	}
	if cfg.LossScale > 0 {
		scaler, err := NewLossScaler(cfg.LossScale, cfg.LossScaleGrowthInterval)
		if err != nil {
			return fail(err)
		}
		opts = append(opts, WithLossScaler(scaler))
	}
	hook := newEpochHookCallback(callback, recipe.onEpochEnd, nil)
	trainer, err := NewOptimizerTrainer(cfg.Epochs, numBatches, optimizer,
		optim.Parameters(model), cfg.GradientClipNorm, nil, recipe.trainStep, hook, tape, opts...)
	if err != nil {
		return fail(err)
	}
	recipe.trainer = trainer
	return recipe, nil
}

// Model mengembalikan modul resep.
func (r *MLPRegressor) Model() nn.Module {
	if r == nil {
		return nil
	}
	return r.model
}

// LastEvalResult mengembalikan hasil evaluasi berkala terakhir, atau nil
// bila belum ada.
func (r *MLPRegressor) LastEvalResult() *EvalResult {
	if r == nil {
		return nil
	}
	return r.lastEval
}

// Close menutup tape, model, dan optimizer milik resep.
func (r *MLPRegressor) Close() error {
	if r == nil {
		return nil
	}
	r.closeIterator()
	var combined error
	combined = errors.Join(combined, r.model.Close())
	combined = errors.Join(combined, r.opt.Close())
	combined = errors.Join(combined, r.tape.Close())
	return combined
}

func (r *MLPRegressor) closeIterator() {
	if r.iter != nil {
		_ = r.iter.Close()
		r.iter = nil
	}
}

func (r *MLPRegressor) nextBatch(ctx context.Context, epoch int) (*data.Batch, error) {
	if r.iter == nil || epoch != r.iterEpoch {
		r.closeIterator()
		iterator, err := r.loader.Iterate(ctx)
		if err != nil {
			return nil, err
		}
		r.iter = iterator
		r.iterEpoch = epoch
	}
	batch, err := r.iter.Next(ctx)
	if errors.Is(err, io.EOF) {
		return nil, fmt.Errorf("%w: dataset exhausted before epoch end", errs.ErrInvalidState)
	}
	return batch, err
}

func (r *MLPRegressor) trainStep(ctx context.Context, epoch int, batchIndex int64) (float64, error) {
	nnCtx := NNContextFromContext(ctx)
	if nnCtx == nil {
		return 0, fmt.Errorf("%w: trainer nn context unavailable", errs.ErrInvalidState)
	}
	batch, err := r.nextBatch(ctx, epoch)
	if err != nil {
		return 0, err
	}
	inputTensor, targetTensor, err := mlpBatchTensors(batch, r.inputDim)
	if err != nil {
		return 0, err
	}
	inputVar, err := r.tape.NewVariable(inputTensor, false)
	_ = inputTensor.Close()
	if err != nil {
		_ = targetTensor.Close()
		return 0, err
	}
	targetVar, err := r.tape.NewVariable(targetTensor, false)
	_ = targetTensor.Close()
	if err != nil {
		return 0, err
	}
	pred, err := r.model.Forward(nnCtx, inputVar)
	if err != nil {
		return 0, err
	}
	lossVar, err := r.mse.Forward(nnCtx, pred, targetVar)
	if err != nil {
		return 0, err
	}
	lossTensor, err := lossVar.Value()
	if err != nil {
		return 0, err
	}
	values, err := tensor.Read[float64](lossTensor)
	_ = lossTensor.Close()
	if err != nil {
		return 0, err
	}
	if len(values) < 1 {
		return 0, fmt.Errorf("%w: empty loss tensor", errs.ErrInvalidState)
	}
	if err := r.tape.Backward(ctx, lossVar); err != nil {
		return 0, err
	}
	return values[0], nil
}

func (r *MLPRegressor) onEpochEnd(ctx context.Context, epochResult *EpochResult) error {
	if r.sched != nil {
		if err := r.sched.Step(r.opt); err != nil {
			return err
		}
	}
	r.closeIterator()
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
	if shouldStop && r.trainer != nil {
		r.trainer.RequestStop()
	}
	return nil
}

// Train menjalankan resep sampai selesai, berhenti anggun (early
// stopping), atau gagal.
func (r *MLPRegressor) Train(ctx context.Context) (*TrainResult, error) {
	if r == nil {
		return nil, fmt.Errorf("%w: nil mlp regressor", errs.ErrInvalidArgument)
	}
	if ctx == nil {
		return nil, context.Canceled
	}
	defer r.closeIterator()
	return r.trainer.Run(ctx)
}

// Evaluate menjalankan evaluasi streaming deterministik pada loader resep
// dalam mode eval (mode modul sebelumnya dipulihkan setelahnya).
func (r *MLPRegressor) Evaluate(ctx context.Context) (*EvalResult, error) {
	if r == nil {
		return nil, fmt.Errorf("%w: nil mlp regressor", errs.ErrInvalidArgument)
	}
	restoreMode := enforceModuleMode(r.model, false)
	defer restoreMode()

	step := func(ctx context.Context, batch *data.Batch) (float64, int64, error) {
		nnCtx, err := nn.NewContext(r.tape)
		if err != nil {
			return 0, 0, err
		}
		inputTensor, targetTensor, err := mlpBatchTensors(batch, r.inputDim)
		if err != nil {
			return 0, 0, err
		}
		inputVar, err := r.tape.NewVariable(inputTensor, false)
		_ = inputTensor.Close()
		if err != nil {
			_ = targetTensor.Close()
			return 0, 0, err
		}
		targetVar, err := r.tape.NewVariable(targetTensor, false)
		_ = targetTensor.Close()
		if err != nil {
			return 0, 0, err
		}
		pred, err := r.model.Forward(nnCtx, inputVar)
		if err != nil {
			return 0, 0, err
		}
		lossVar, err := r.mse.Forward(nnCtx, pred, targetVar)
		if err != nil {
			return 0, 0, err
		}
		lossTensor, err := lossVar.Value()
		if err != nil {
			return 0, 0, err
		}
		values, err := tensor.Read[float64](lossTensor)
		_ = lossTensor.Close()
		if err != nil {
			return 0, 0, err
		}
		if len(values) < 1 {
			return 0, 0, fmt.Errorf("%w: empty loss tensor", errs.ErrInvalidState)
		}
		return values[0], int64(batch.Len()), nil
	}
	return EvaluateBatches(ctx, r.loader, step, nil)
}
