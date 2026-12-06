package training

import (
	"context"
	"fmt"
	"math"
	"path/filepath"
	"testing"

	"github.com/adhitiad/gotorch/src/data"
	"github.com/adhitiad/gotorch/src/errs"
)

// recipeSliceDataset adalah dataset in-memory untuk fixture resep.
type recipeSliceDataset struct {
	samples []data.Sample
	closed  bool
}

func (d *recipeSliceDataset) Len() int64 { return int64(len(d.samples)) }

func (d *recipeSliceDataset) At(ctx context.Context, index int64) (data.Sample, error) {
	if err := ctx.Err(); err != nil {
		return data.Sample{}, err
	}
	if d.closed {
		return data.Sample{}, fmt.Errorf("%w: recipe slice dataset closed", errs.ErrInvalidState)
	}
	if index < 0 || index >= int64(len(d.samples)) {
		return data.Sample{}, fmt.Errorf("%w: index %d outside [0,%d)", errs.ErrOutOfBounds, index, len(d.samples))
	}
	return d.samples[index].Clone(), nil
}

func (d *recipeSliceDataset) Close() error {
	d.closed = true
	return nil
}

func newMLPFixtureLoader(t *testing.T, samplerSeed int64) (*data.DataLoader, *data.RandomSampler) {
	t.Helper()
	samples := make([]data.Sample, 0, 8)
	for x := 1; x <= 8; x++ {
		sample, err := data.NewSample(map[string]any{
			"x": []float64{float64(x)},
			"y": []float64{2*float64(x) + 1},
		})
		if err != nil {
			t.Fatalf("NewSample: %v", err)
		}
		samples = append(samples, sample)
	}
	dataset := &recipeSliceDataset{samples: samples}
	t.Cleanup(func() { _ = dataset.Close() })

	sampler, err := data.NewRandomSampler(8, samplerSeed)
	if err != nil {
		t.Fatalf("NewRandomSampler: %v", err)
	}
	batcher, err := data.NewBatcher(4, data.KeepLast, data.DefaultCollate)
	if err != nil {
		t.Fatalf("NewBatcher: %v", err)
	}
	loader, err := data.NewDataLoader(batcher, dataset, sampler, 1, 0)
	if err != nil {
		t.Fatalf("NewDataLoader: %v", err)
	}
	return loader, sampler
}

func mlpTestConfig(epochs int, seed int64) RecipeConfig {
	cfg := DefaultRecipeConfig()
	cfg.Epochs = epochs
	cfg.Seed = seed
	cfg.LearningRate = 0.01
	cfg.Optimizer = "adam"
	cfg.Scheduler = "exponential"
	cfg.Gamma = 0.9
	cfg.BatchSize = 4
	return cfg
}

func epochLosses(result *TrainResult) []float64 {
	losses := make([]float64, len(result.EpochResults))
	for i, epoch := range result.EpochResults {
		losses[i] = epoch.Loss
	}
	return losses
}

func TestMLPRecipeDeterministicAndDecreasing(t *testing.T) {
	run := func() []float64 {
		loader, sampler := newMLPFixtureLoader(t, 7)
		recipe, err := NewMLPRegressor(mlpTestConfig(6, 7), 1, 8, loader, sampler, nil)
		if err != nil {
			t.Fatalf("NewMLPRegressor: %v", err)
		}
		defer recipe.Close()
		result, err := recipe.Train(context.Background())
		if err != nil {
			t.Fatalf("Train: %v", err)
		}
		return epochLosses(result)
	}

	first := run()
	second := run()
	if len(first) != 6 {
		t.Fatalf("jumlah epok loss = %d, want 6", len(first))
	}
	for i := range first {
		if first[i] != second[i] {
			t.Fatalf("epok %d tidak deterministik: %g vs %g", i, first[i], second[i])
		}
	}
	if !(first[len(first)-1] < first[0]) {
		t.Fatalf("loss tidak menurun: pertama %g terakhir %g", first[0], first[len(first)-1])
	}
}

func TestMLPRecipeSaveResumeEquivalence(t *testing.T) {
	// Referensi tanpa interupsi.
	fullLoader, fullSampler := newMLPFixtureLoader(t, 7)
	full, err := NewMLPRegressor(mlpTestConfig(6, 7), 1, 8, fullLoader, fullSampler, nil)
	if err != nil {
		t.Fatalf("NewMLPRegressor penuh: %v", err)
	}
	defer full.Close()
	fullResult, err := full.Train(context.Background())
	if err != nil {
		t.Fatalf("Train penuh: %v", err)
	}
	fullLosses := epochLosses(fullResult)

	// Terputus setelah 3 epok lalu checkpoint.
	partLoader, partSampler := newMLPFixtureLoader(t, 7)
	part, err := NewMLPRegressor(mlpTestConfig(3, 7), 1, 8, partLoader, partSampler, nil)
	if err != nil {
		t.Fatalf("NewMLPRegressor parsial: %v", err)
	}
	defer part.Close()
	partResult, err := part.Train(context.Background())
	if err != nil {
		t.Fatalf("Train parsial: %v", err)
	}
	for i, loss := range epochLosses(partResult) {
		if loss != fullLosses[i] {
			t.Fatalf("loss parsial epok %d = %g, want identik %g", i, loss, fullLosses[i])
		}
	}
	path := filepath.Join(t.TempDir(), "mlp.bin")
	if err := part.Checkpoint(path); err != nil {
		t.Fatalf("Checkpoint: %v", err)
	}

	// Lanjutan pada resep baru dengan seed salah di mana-mana.
	resumedLoader, resumedSampler := newMLPFixtureLoader(t, 99)
	resumed, err := NewMLPRegressor(mlpTestConfig(3, 1234), 1, 8, resumedLoader, resumedSampler, nil)
	if err != nil {
		t.Fatalf("NewMLPRegressor lanjutan: %v", err)
	}
	defer resumed.Close()
	if err := resumed.Restore(path); err != nil {
		t.Fatalf("Restore: %v", err)
	}
	resumedResult, err := resumed.Train(context.Background())
	if err != nil {
		t.Fatalf("Train lanjutan: %v", err)
	}
	resumedLosses := epochLosses(resumedResult)
	if len(resumedLosses) != 3 {
		t.Fatalf("loss lanjutan = %d epok, want 3", len(resumedLosses))
	}
	for i, loss := range resumedLosses {
		if diff := math.Abs(loss - fullLosses[3+i]); diff > 1e-9 {
			t.Fatalf("loss lanjutan epok %d divergen: %g vs referensi %g (selisih %g)", i, loss, fullLosses[3+i], diff)
		}
	}
}

func TestMLPRecipeEvaluateDeterministic(t *testing.T) {
	loader, sampler := newMLPFixtureLoader(t, 7)
	recipe, err := NewMLPRegressor(mlpTestConfig(2, 7), 1, 8, loader, sampler, nil)
	if err != nil {
		t.Fatalf("NewMLPRegressor: %v", err)
	}
	defer recipe.Close()
	if _, err := recipe.Train(context.Background()); err != nil {
		t.Fatalf("Train: %v", err)
	}

	first, err := recipe.Evaluate(context.Background())
	if err != nil {
		t.Fatalf("Evaluate pertama: %v", err)
	}
	second, err := recipe.Evaluate(context.Background())
	if err != nil {
		t.Fatalf("Evaluate kedua: %v", err)
	}
	if first.Loss != second.Loss || first.BatchCount != second.BatchCount {
		t.Fatalf("evaluasi tidak deterministik: %+v vs %+v", first, second)
	}
	if first.BatchCount != loader.Len() {
		t.Fatalf("BatchCount evaluasi = %d, want %d", first.BatchCount, loader.Len())
	}
}

func TestMLPRecipeEarlyStoppingAndBestCheckpoint(t *testing.T) {
	loader, sampler := newMLPFixtureLoader(t, 7)
	cfg := mlpTestConfig(6, 7)
	cfg.LearningRate = 5 // divergen: loss memburuk setelah epok pertama
	cfg.Scheduler = "constant"
	cfg.EarlyStopping = &EarlyStoppingPolicy{Metric: "loss", Direction: MetricMinimize, Patience: 1}
	bestPath := filepath.Join(t.TempDir(), "best.bin")
	cfg.BestCheckpointPath = bestPath

	recipe, err := NewMLPRegressor(cfg, 1, 8, loader, sampler, nil)
	if err != nil {
		t.Fatalf("NewMLPRegressor: %v", err)
	}
	defer recipe.Close()
	result, err := recipe.Train(context.Background())
	if err != nil {
		t.Fatalf("Train: %v", err)
	}
	if result.EpochsCompleted >= 6 {
		t.Fatalf("EpochsCompleted = %d, want berhenti dini sebelum 6 epok", result.EpochsCompleted)
	}
	if recipe.trainer.State() != StateCompleted {
		t.Fatalf("State trainer = %s, want completed", recipe.trainer.State())
	}

	best, err := Load(bestPath)
	if err != nil {
		t.Fatalf("Load best checkpoint: %v", err)
	}
	if best.Epoch < 1 || int(best.Epoch) >= result.EpochsCompleted {
		t.Fatalf("best checkpoint Epoch = %d, want epok terbaik sebelum epok berhenti (%d)", best.Epoch, result.EpochsCompleted)
	}
}

func TestMLPRecipePeriodicEvaluation(t *testing.T) {
	loader, sampler := newMLPFixtureLoader(t, 7)
	cfg := mlpTestConfig(4, 7)
	cfg.EvalEveryEpochs = 2
	recipe, err := NewMLPRegressor(cfg, 1, 8, loader, sampler, nil)
	if err != nil {
		t.Fatalf("NewMLPRegressor: %v", err)
	}
	defer recipe.Close()
	if _, err := recipe.Train(context.Background()); err != nil {
		t.Fatalf("Train: %v", err)
	}
	eval := recipe.LastEvalResult()
	if eval == nil {
		t.Fatal("LastEvalResult nil setelah evaluasi berkala")
	}
	if eval.BatchCount != loader.Len() {
		t.Fatalf("BatchCount evaluasi berkala = %d, want %d", eval.BatchCount, loader.Len())
	}
}
