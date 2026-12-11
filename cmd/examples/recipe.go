package main

import (
	"context"
	"fmt"
	"io"
	"os"
	"path/filepath"

	"github.com/adhitiad/gotorch/src/data"
	"github.com/adhitiad/gotorch/src/dtype"
	"github.com/adhitiad/gotorch/src/training"
	"github.com/adhitiad/gotorch/src/transformer"
)

// recipeExampleDataset adalah dataset in-memory kecil untuk contoh resep.
type recipeExampleDataset struct {
	samples []data.Sample
	closed  bool
}

func (d *recipeExampleDataset) Len() int64 { return int64(len(d.samples)) }

func (d *recipeExampleDataset) At(ctx context.Context, index int64) (data.Sample, error) {
	if err := ctx.Err(); err != nil {
		return data.Sample{}, err
	}
	if d.closed {
		return data.Sample{}, fmt.Errorf("recipe example dataset closed")
	}
	if index < 0 || index >= int64(len(d.samples)) {
		return data.Sample{}, fmt.Errorf("recipe example dataset index %d out of range", index)
	}
	return d.samples[index].Clone(), nil
}

func (d *recipeExampleDataset) Close() error {
	d.closed = true
	return nil
}

func runMLPRecipe(out io.Writer) error {
	ctx := context.Background()
	samples := make([]data.Sample, 0, 8)
	for x := 1; x <= 8; x++ {
		sample, err := data.NewSample(map[string]any{
			"x": []float64{float64(x)},
			"y": []float64{2*float64(x) + 1},
		})
		if err != nil {
			return fmt.Errorf("NewSample: %w", err)
		}
		samples = append(samples, sample)
	}
	dataset := &recipeExampleDataset{samples: samples}
	defer dataset.Close()

	sampler, err := data.NewRandomSampler(8, 7)
	if err != nil {
		return fmt.Errorf("NewRandomSampler: %w", err)
	}
	batcher, err := data.NewBatcher(4, data.KeepLast, data.DefaultCollate)
	if err != nil {
		return fmt.Errorf("NewBatcher: %w", err)
	}
	loader, err := data.NewDataLoader(batcher, dataset, sampler, 1, 0)
	if err != nil {
		return fmt.Errorf("NewDataLoader: %w", err)
	}

	cfg := training.DefaultRecipeConfig()
	cfg.Epochs = 12
	cfg.Seed = 7
	cfg.LearningRate = 0.05
	cfg.Optimizer = "adam"
	cfg.Scheduler = "constant"
	cfg.BatchSize = 4

	recipe, err := training.NewMLPRegressor(cfg, 1, 8, loader, sampler, nil)
	if err != nil {
		return fmt.Errorf("NewMLPRegressor: %w", err)
	}
	defer recipe.Close()

	result, err := recipe.Train(ctx)
	if err != nil {
		return fmt.Errorf("train: %w", err)
	}
	firstLoss := result.EpochResults[0].Loss
	lastLoss := result.EpochResults[len(result.EpochResults)-1].Loss
	fmt.Fprintf(out, "stage=1 epochs=%d first_loss=%.4f final_loss=%.4f\n", result.EpochsCompleted, firstLoss, lastLoss)

	evalResult, err := recipe.Evaluate(ctx)
	if err != nil {
		return fmt.Errorf("evaluate: %w", err)
	}
	fmt.Fprintf(out, "stage=2 eval_loss=%.4f decreased=%v\n", evalResult.Loss, lastLoss < firstLoss)

	dir, err := os.MkdirTemp("", "gotorch-example-mlp-")
	if err != nil {
		return fmt.Errorf("MkdirTemp: %w", err)
	}
	defer os.RemoveAll(dir)
	checkpointPath := filepath.Join(dir, "mlp.bin")
	if err := recipe.Checkpoint(checkpointPath); err != nil {
		return fmt.Errorf("checkpoint: %w", err)
	}

	restored, err := training.NewMLPRegressor(cfg, 1, 8, loader, sampler, nil)
	if err != nil {
		return fmt.Errorf("NewMLPRegressor restored: %w", err)
	}
	defer restored.Close()
	if err := restored.Restore(checkpointPath); err != nil {
		return fmt.Errorf("restore: %w", err)
	}
	restoredEval, err := restored.Evaluate(ctx)
	if err != nil {
		return fmt.Errorf("evaluate restored: %w", err)
	}
	fmt.Fprintf(out, "stage=3 resumed=true restored_eval_loss=%.4f\n", restoredEval.Loss)
	return nil
}

func runTransformerRecipe(out io.Writer) error {
	ctx := context.Background()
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
			return fmt.Errorf("NewSample: %w", err)
		}
		samples = append(samples, sample)
	}
	dataset := &recipeExampleDataset{samples: samples}
	defer dataset.Close()

	sampler, err := data.NewRandomSampler(int64(len(samples)), 7)
	if err != nil {
		return fmt.Errorf("NewRandomSampler: %w", err)
	}
	batcher, err := data.NewBatcher(2, data.KeepLast, data.DefaultCollate)
	if err != nil {
		return fmt.Errorf("NewBatcher: %w", err)
	}
	loader, err := data.NewDataLoader(batcher, dataset, sampler, 1, 0)
	if err != nil {
		return fmt.Errorf("NewDataLoader: %w", err)
	}

	cfg := training.DefaultRecipeConfig()
	cfg.Epochs = 4
	cfg.Seed = 7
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
	recipe, err := training.NewTransformerRecipe(cfg, modelCfg, loader, sampler, nil)
	if err != nil {
		return fmt.Errorf("NewTransformerRecipe: %w", err)
	}
	defer recipe.Close()

	result, err := recipe.Train(ctx)
	if err != nil {
		return fmt.Errorf("train: %w", err)
	}
	firstLoss := result.EpochResults[0].Loss
	lastLoss := result.EpochResults[len(result.EpochResults)-1].Loss
	fmt.Fprintf(out, "stage=1 epochs=%d first_loss=%.4f final_loss=%.4f\n", result.EpochsCompleted, firstLoss, lastLoss)

	evalResult, err := recipe.Evaluate(ctx)
	if err != nil {
		return fmt.Errorf("evaluate: %w", err)
	}
	fmt.Fprintf(out, "stage=2 eval_loss=%.4f\n", evalResult.Loss)
	return nil
}
