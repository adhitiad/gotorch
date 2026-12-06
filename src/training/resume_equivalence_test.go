package training

import (
	"context"
	"math"
	"math/rand"
	"path/filepath"
	"testing"

	"github.com/adhitiad/gotorch/src/autograd"
	"github.com/adhitiad/gotorch/src/data"
	"github.com/adhitiad/gotorch/src/dtype"
	"github.com/adhitiad/gotorch/src/errs"
	"github.com/adhitiad/gotorch/src/nn"
	"github.com/adhitiad/gotorch/src/optim"
	"github.com/adhitiad/gotorch/src/rng"
	"github.com/adhitiad/gotorch/src/tensor"
)

// equivHarness adalah harness pelatihan kecil yang deterministik: regresi
// linear y = 2x + 1 dengan noise dari rng.Generator, urutan sampel dari
// RandomSampler, SGD momentum, dan scheduler eksponensial yang melangkah
// di akhir setiap epok. Seluruh komponen stateful dapat di-checkpoint.
type equivHarness struct {
	tape       *autograd.Tape
	ctx        *nn.Context
	linear     *nn.Linear
	mse        *nn.MSELoss
	opt        *optim.SGD
	sched      optim.Scheduler
	gen        *rng.Generator
	sampler    *data.RandomSampler
	losses     []float64
	numBatches int64
}

func newEquivHarness(t *testing.T, initSeed, genSeed, samplerSeed int64) *equivHarness {
	t.Helper()

	tape := autograd.NewTape()
	t.Cleanup(func() { _ = tape.Close() })
	nctx, err := nn.NewContext(tape)
	if err != nil {
		t.Fatalf("NewContext: %v", err)
	}
	if err := nn.RegisterOperations(tape); err != nil {
		t.Fatalf("RegisterOperations: %v", err)
	}
	linear, err := nn.NewLinear("lin", nn.LinearConfig{
		In: 1, Out: 1, DType: dtype.Float64, Bias: true,
		RNG: rand.New(rand.NewSource(initSeed)),
	})
	if err != nil {
		t.Fatalf("NewLinear: %v", err)
	}
	t.Cleanup(func() { _ = linear.Close() })
	mse, err := nn.NewMSELoss("mse", nn.ReductionMean)
	if err != nil {
		t.Fatalf("NewMSELoss: %v", err)
	}
	t.Cleanup(func() { _ = mse.Close() })
	opt, err := optim.NewSGD(optim.SGDConfig{LearningRate: 0.01, Momentum: 0.9})
	if err != nil {
		t.Fatalf("NewSGD: %v", err)
	}
	t.Cleanup(func() { _ = opt.Close() })
	sched, err := optim.ExponentialSchedule(0.01, 0.5)
	if err != nil {
		t.Fatalf("ExponentialSchedule: %v", err)
	}
	sampler, err := data.NewRandomSampler(8, samplerSeed)
	if err != nil {
		t.Fatalf("NewRandomSampler: %v", err)
	}

	return &equivHarness{
		tape: tape, ctx: nctx, linear: linear, mse: mse,
		opt: opt, sched: sched, gen: rng.New(genSeed), sampler: sampler,
		numBatches: 8,
	}
}

func (h *equivHarness) step(ctx context.Context, epoch int, batchIndex int64) (float64, error) {
	index, err := h.sampler.Index(ctx, batchIndex)
	if err != nil {
		return 0, err
	}
	x := float64(index + 1)
	y := 2*x + 1 + h.gen.Float64()*0.001

	if err := h.tape.ZeroGrad(); err != nil {
		return 0, err
	}
	// Context baru per langkah: nn.Context meng-cache variabel parameter
	// dari snapshot nilai saat pertama dipakai, sehingga context yang
	// dipakai ulang akan melihat bobot basi setelah optimizer melangkah.
	stepCtx, err := nn.NewContext(h.tape)
	if err != nil {
		return 0, err
	}
	inputTensor, err := tensor.From[float64]([]float64{x}, 1, 1)
	if err != nil {
		return 0, err
	}
	inputVar, err := h.tape.NewVariable(inputTensor, false)
	_ = inputTensor.Close()
	if err != nil {
		return 0, err
	}
	pred, err := h.linear.Forward(stepCtx, inputVar)
	if err != nil {
		return 0, err
	}
	targetTensor, err := tensor.From[float64]([]float64{y}, 1, 1)
	if err != nil {
		return 0, err
	}
	targetVar, err := h.tape.NewVariable(targetTensor, false)
	_ = targetTensor.Close()
	if err != nil {
		return 0, err
	}
	lossVar, err := h.mse.Forward(stepCtx, pred, targetVar)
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
		return 0, errs.ErrInvalidArgument
	}

	if err := h.tape.Backward(ctx, lossVar); err != nil {
		return 0, err
	}
	if err := h.opt.Step(stepCtx, optim.Parameters(h.linear)); err != nil {
		return 0, err
	}
	if batchIndex == h.numBatches-1 {
		if err := h.sched.Step(h.opt); err != nil {
			return 0, err
		}
	}

	h.losses = append(h.losses, values[0])
	return values[0], nil
}

func (h *equivHarness) finalValues(t *testing.T) (weight, bias float64) {
	t.Helper()
	weightValues, err := tensor.Read[float64](h.linear.Weight.Value())
	if err != nil {
		t.Fatalf("baca weight akhir: %v", err)
	}
	biasValues, err := tensor.Read[float64](h.linear.Bias.Value())
	if err != nil {
		t.Fatalf("baca bias akhir: %v", err)
	}
	return weightValues[0], biasValues[0]
}

// TestResumeEquivalenceUninterrupted adalah bukti penerimaan T7.4: run yang
// diinterupsi setelah satu epok, di-checkpoint, lalu dipulihkan ke harness
// yang baru (dengan seed awal yang salah di semua komponen) menghasilkan
// loss dan bobot akhir yang identik dengan run tanpa interupsi.
func TestResumeEquivalenceUninterrupted(t *testing.T) {
	// Referensi tanpa interupsi.
	full := newEquivHarness(t, 7, 99, 7)
	fullLoop, err := NewTrainLoop(3, 8, full.step, nil, nil)
	if err != nil {
		t.Fatalf("NewTrainLoop penuh: %v", err)
	}
	if _, err := fullLoop.Run(context.Background()); err != nil {
		t.Fatalf("run penuh: %v", err)
	}
	if len(full.losses) != 24 {
		t.Fatalf("loss run penuh = %d entri, want 24", len(full.losses))
	}
	if !(full.losses[0] > full.losses[23]) {
		t.Fatalf("loss tidak menurun selama run penuh: pertama %g terakhir %g", full.losses[0], full.losses[23])
	}

	// Fase pertama: satu epok identik, lalu checkpoint v3 penuh.
	part := newEquivHarness(t, 7, 99, 7)
	partLoop, err := NewTrainLoop(1, 8, part.step, nil, nil)
	if err != nil {
		t.Fatalf("NewTrainLoop parsial: %v", err)
	}
	if _, err := partLoop.Run(context.Background()); err != nil {
		t.Fatalf("run parsial: %v", err)
	}
	if len(part.losses) != 8 {
		t.Fatalf("loss parsial = %d entri, want 8", len(part.losses))
	}
	for i := range part.losses {
		if part.losses[i] != full.losses[i] {
			t.Fatalf("loss parsial[%d] = %g, want identik dengan run penuh %g", i, part.losses[i], full.losses[i])
		}
	}

	params := optim.Parameters(part.linear)
	modelState, err := nn.StateDictOf(part.linear)
	if err != nil {
		t.Fatalf("StateDictOf: %v", err)
	}
	defer modelState.Close()
	optBytes, err := part.opt.MarshalState(params)
	if err != nil {
		t.Fatalf("MarshalState optimizer: %v", err)
	}
	schedState, err := part.sched.(optim.StatefulScheduler).MarshalState()
	if err != nil {
		t.Fatalf("MarshalState scheduler: %v", err)
	}
	samplerState, err := part.sampler.MarshalState()
	if err != nil {
		t.Fatalf("MarshalState sampler: %v", err)
	}
	genState := part.gen.State()

	cp := NewCheckpoint(1, 8, part.opt.LearningRate(), genState.Seed, modelState)
	cp.RNGDrawCount = int64(genState.DrawCount)
	cp.SchedulerStep = 1
	cp.SchedulerLR = part.sched.LastLearningRate()
	cp.Optimizer = optBytes
	cp.WithSchedulerState(schedState)
	cp.WithSamplerState(samplerState)
	path := filepath.Join(t.TempDir(), "equiv.bin")
	if err := cp.Save(path); err != nil {
		t.Fatalf("Save checkpoint: %v", err)
	}

	// Fase kedua: harness baru dengan seed awal yang salah di mana-mana.
	resumed := newEquivHarness(t, 1234, 555, 999)
	manager := NewResumeManager(path)
	result, err := manager.Resume()
	if err != nil {
		t.Fatalf("Resume: %v", err)
	}
	if !result.Resumed {
		t.Fatal("Resume melaporkan tidak resumed")
	}
	if err := result.RestoreAll(resumed.linear, resumed.opt, optim.Parameters(resumed.linear), resumed.sched, resumed.sampler); err != nil {
		t.Fatalf("RestoreAll: %v", err)
	}
	restoredGen := result.RestoreRNG()
	_ = restoredGen
	resumed.gen = restoredGen

	restLoop, err := NewTrainLoop(2, 8, resumed.step, nil, nil)
	if err != nil {
		t.Fatalf("NewTrainLoop lanjutan: %v", err)
	}
	if _, err := restLoop.Run(context.Background()); err != nil {
		t.Fatalf("run lanjutan: %v", err)
	}
	if len(resumed.losses) != 16 {
		t.Fatalf("loss lanjutan = %d entri, want 16", len(resumed.losses))
	}

	maxDiff := 0.0
	for i := range resumed.losses {
		diff := math.Abs(resumed.losses[i] - full.losses[8+i])
		if math.IsNaN(diff) {
			t.Fatalf("loss lanjutan[%d] NaN (resumed %g, full %g)", i, resumed.losses[i], full.losses[8+i])
		}
		if diff > maxDiff {
			maxDiff = diff
		}
	}
	if maxDiff > 1e-12 {
		t.Fatalf("loss resumed divergen dari referensi: selisih maks %g\npenuh=%v\nlanjutan=%v", maxDiff, full.losses, resumed.losses)
	}

	fullWeight, fullBias := full.finalValues(t)
	resumedWeight, resumedBias := resumed.finalValues(t)
	if math.Abs(fullWeight-resumedWeight) > 1e-12 || math.Abs(fullBias-resumedBias) > 1e-12 {
		t.Fatalf("bobot akhir divergen: penuh (w=%g b=%g), resumed (w=%g b=%g)",
			fullWeight, fullBias, resumedWeight, resumedBias)
	}
}
