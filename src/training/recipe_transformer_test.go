package training

import (
	"context"
	"math"
	"path/filepath"
	"testing"

	"github.com/adhitiad/gotorch/src/data"
	"github.com/adhitiad/gotorch/src/dtype"
	"github.com/adhitiad/gotorch/src/transformer"
)

func newTransformerFixtureLoader(t *testing.T, samplerSeed int64) (*data.DataLoader, *data.RandomSampler) {
	t.Helper()
	sequences := [][]int64{
		{1, 2, 3, 4},
		{2, 3, 4, 5},
		{3, 4, 5, 6},
		{1, 3, 5, 2},
		{2, 4, 6, 1},
		{6, 5, 4, 3},
	}
	samples := make([]data.Sample, 0, len(sequences))
	for _, seq := range sequences {
		sample, err := data.NewSample(map[string]any{
			"input_ids":  append([]int64(nil), seq[:3]...),
			"target_ids": append([]int64(nil), seq[3:]...),
		})
		if err != nil {
			t.Fatalf("NewSample: %v", err)
		}
		samples = append(samples, sample)
	}
	dataset := &recipeSliceDataset{samples: samples}
	t.Cleanup(func() { _ = dataset.Close() })

	sampler, err := data.NewRandomSampler(int64(len(samples)), samplerSeed)
	if err != nil {
		t.Fatalf("NewRandomSampler: %v", err)
	}
	batcher, err := data.NewBatcher(2, data.KeepLast, data.DefaultCollate)
	if err != nil {
		t.Fatalf("NewBatcher: %v", err)
	}
	loader, err := data.NewDataLoader(batcher, dataset, sampler, 1, 0)
	if err != nil {
		t.Fatalf("NewDataLoader: %v", err)
	}
	return loader, sampler
}

func transformerTestConfig(epochs int, seed int64) (RecipeConfig, transformer.ModelConfig) {
	cfg := DefaultRecipeConfig()
	cfg.Epochs = epochs
	cfg.Seed = seed
	cfg.LearningRate = 0.03
	cfg.Optimizer = "adam"
	cfg.Scheduler = "constant"
	cfg.BatchSize = 2
	modelCfg := transformer.ModelConfig{
		VocabularySize: 8,
		HiddenDim:      16,
		Layers:         1,
		QueryHeads:     2,
		MaxSeqLen:      16,
		DType:          dtype.Float32,
	}
	return cfg, modelCfg
}

func TestTransformerRecipeCollectSamples(t *testing.T) {
	loader, _ := newTransformerFixtureLoader(t, 7)
	samples, err := CollectSFTSamples(context.Background(), loader)
	if err != nil {
		t.Fatalf("CollectSFTSamples: %v", err)
	}
	if len(samples) != 6 {
		t.Fatalf("jumlah sampel = %d, want 6", len(samples))
	}
	for i, sample := range samples {
		if len(sample.InputIDs) != 3 || len(sample.TargetIDs) != 1 {
			t.Fatalf("sampel %d: input %v target %v", i, sample.InputIDs, sample.TargetIDs)
		}
	}
}

func TestTransformerRecipeLossDecreasesAndEvaluationDeterministic(t *testing.T) {
	loader, sampler := newTransformerFixtureLoader(t, 7)
	cfg, modelCfg := transformerTestConfig(6, 7)
	recipe, err := NewTransformerRecipe(cfg, modelCfg, loader, sampler, nil)
	if err != nil {
		t.Fatalf("NewTransformerRecipe: %v", err)
	}
	defer recipe.Close()

	result, err := recipe.Train(context.Background())
	if err != nil {
		t.Fatalf("Train: %v", err)
	}
	losses := epochLosses(result)
	if len(losses) != 6 {
		t.Fatalf("jumlah epok = %d, want 6", len(losses))
	}
	if !(losses[len(losses)-1] < losses[0]) {
		t.Fatalf("loss tidak menurun: pertama %g terakhir %g (semua %v)", losses[0], losses[len(losses)-1], losses)
	}

	first, err := recipe.Evaluate(context.Background())
	if err != nil {
		t.Fatalf("Evaluate pertama: %v", err)
	}
	second, err := recipe.Evaluate(context.Background())
	if err != nil {
		t.Fatalf("Evaluate kedua: %v", err)
	}
	if first.Loss != second.Loss {
		t.Fatalf("evaluasi tidak deterministik: %g vs %g", first.Loss, second.Loss)
	}
}

func TestTransformerRecipeSaveResumeEquivalence(t *testing.T) {
	// Referensi tanpa interupsi.
	fullLoader, fullSampler := newTransformerFixtureLoader(t, 7)
	fullCfg, fullModelCfg := transformerTestConfig(4, 7)
	full, err := NewTransformerRecipe(fullCfg, fullModelCfg, fullLoader, fullSampler, nil)
	if err != nil {
		t.Fatalf("NewTransformerRecipe penuh: %v", err)
	}
	defer full.Close()
	fullResult, err := full.Train(context.Background())
	if err != nil {
		t.Fatalf("Train penuh: %v", err)
	}
	fullLosses := epochLosses(fullResult)

	// Terputus setelah 2 epok.
	partLoader, partSampler := newTransformerFixtureLoader(t, 7)
	partCfg, partModelCfg := transformerTestConfig(2, 7)
	part, err := NewTransformerRecipe(partCfg, partModelCfg, partLoader, partSampler, nil)
	if err != nil {
		t.Fatalf("NewTransformerRecipe parsial: %v", err)
	}
	defer part.Close()
	if _, err := part.Train(context.Background()); err != nil {
		t.Fatalf("Train parsial: %v", err)
	}
	path := filepath.Join(t.TempDir(), "lm.bin")
	if err := part.Checkpoint(path); err != nil {
		t.Fatalf("Checkpoint: %v", err)
	}

	// Lanjutan dengan seed salah.
	resumedLoader, resumedSampler := newTransformerFixtureLoader(t, 99)
	resumedCfg, resumedModelCfg := transformerTestConfig(2, 1234)
	resumed, err := NewTransformerRecipe(resumedCfg, resumedModelCfg, resumedLoader, resumedSampler, nil)
	if err != nil {
		t.Fatalf("NewTransformerRecipe lanjutan: %v", err)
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
	if len(resumedLosses) != 2 {
		t.Fatalf("loss lanjutan = %d epok, want 2", len(resumedLosses))
	}
	for i, loss := range resumedLosses {
		diff := math.Abs(loss - fullLosses[2+i])
		if math.IsNaN(diff) || diff > 1e-6 {
			t.Fatalf("loss lanjutan epok %d divergen: %g vs referensi %g (selisih %g)", i, loss, fullLosses[2+i], diff)
		}
	}
}
