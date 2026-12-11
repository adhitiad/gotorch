package training_test

import (
	"context"
	"math"
	"path/filepath"
	"strings"
	"testing"

	"github.com/adhitiad/gotorch/src/data"
	"github.com/adhitiad/gotorch/src/dtype"
	"github.com/adhitiad/gotorch/src/interop"
	"github.com/adhitiad/gotorch/src/training"
)

func t34ExternalLoad(t *testing.T, dir string, tokenizer *data.HuggingFaceByteLevelTokenizer) *interop.LoadedCheckpointModel {
	t.Helper()
	arch, err := interop.ValidateHuggingFaceArchitecture("llama", "LlamaForCausalLM", dtype.Float32)
	if err != nil {
		t.Fatal(err)
	}
	plan := &interop.HuggingFacePlan{
		Architecture:          arch,
		DType:                 dtype.Float32,
		VocabularySize:        260,
		ModelDim:              8,
		HiddenDim:             16,
		QueryHeads:            2,
		KeyValueHeads:         1,
		HeadDim:               4,
		Layers:                2,
		MaxPositionEmbeddings: 128,
		RoPETheta:             10000,
		BOS:                   []int64{256},
		EOS:                   []int64{257},
		PAD:                   []int64{257},
		TieWordEmbeddings:     true,
		HasTieWordEmbeddings:  true,
	}
	loaded, err := interop.LoadExecutableHuggingFaceCheckpoint(context.Background(), plan, dir, tokenizer, "t34-tiny-rev", interop.ModelBuildOptions{})
	if err != nil {
		t.Fatalf("load tiny checkpoint: %v", err)
	}
	t.Cleanup(func() { _ = loaded.Model.Close() })
	return loaded
}

func t34ExternalRecipe(t *testing.T, loaded *interop.LoadedCheckpointModel, epochs int, seed int64) *training.LoadedModelRecipe {
	t.Helper()
	ctx := context.Background()
	jsonl := "{\"instruction\":\"Say the number one.\",\"input\":\"\",\"output\":\"One.\"}\n" +
		"{\"instruction\":\"Add one and one.\",\"input\":\"\",\"output\":\"Two.\"}\n"
	dataset, err := data.NewSourceDataset(ctx, data.NewJSONLSourceFromReader(strings.NewReader(jsonl)), 10)
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { _ = dataset.Close() })
	tmpl, ok := data.LookupChatTemplate("chatml/1")
	if !ok {
		t.Fatal("chatml/1 tidak ditemukan")
	}
	collate, err := data.NewInstructionCollateWithConfig(loaded.Tokenizer, data.InstructionCollateConfig{
		MaxLen: 128, Truncate: data.TruncateNone, Template: tmpl,
		TokenizerRevision: "synthetic-t34/1", StartToken: "<|im_start|>",
		EOSToken: "<|im_end|>", PadToken: "<|endoftext|>",
	})
	if err != nil {
		t.Fatal(err)
	}
	sampler, err := data.NewSequentialSampler(2)
	if err != nil {
		t.Fatal(err)
	}
	batcher, err := data.NewBatcher(2, data.KeepLast, collate.Collate)
	if err != nil {
		t.Fatal(err)
	}
	loader, err := data.NewDataLoader(batcher, dataset, sampler, 1, 0)
	if err != nil {
		t.Fatal(err)
	}
	cfg := training.DefaultRecipeConfig()
	cfg.Epochs = epochs
	cfg.Seed = seed
	cfg.LearningRate = 0.03
	cfg.Optimizer = "adam"
	cfg.Scheduler = "exponential"
	cfg.Gamma = 0.9
	recipe, err := training.NewLoadedModelRecipe(cfg, loaded.Model, loaded.Tokenizer, loader, sampler, training.LoadedModelIdentity{
		SourceRevision:    loaded.Summary.SourceRevision,
		TokenizerRevision: "synthetic-t34/1",
		TemplateVersion:   "chatml/1",
	}, nil)
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { _ = recipe.Close() })
	return recipe
}

func TestT34LoadedCheckpointResumeThroughTASK32(t *testing.T) {
	ctx := context.Background()
	tokenizer := t34ExternalTokenizer(t)
	dir := t.TempDir()
	entries := t34ExternalEntries(t)
	defer func() {
		for _, e := range entries {
			_ = e.Tensor.Close()
		}
	}()
	if err := interop.WriteSafetensorsFile(filepath.Join(dir, "model.safetensors"), entries, nil, interop.DefaultSafetensorsLimits()); err != nil {
		t.Fatal(err)
	}
	path := filepath.Join(t.TempDir(), "loaded-resume.bin")

	referenceLoaded := t34ExternalLoad(t, dir, tokenizer)
	reference := t34ExternalRecipe(t, referenceLoaded, 4, 7)
	refResult, err := reference.Train(ctx)
	if err != nil {
		t.Fatal(err)
	}
	refParams := t34ExternalParam(t, referenceLoaded, "embedding.weight")

	partLoaded := t34ExternalLoad(t, dir, tokenizer)
	part := t34ExternalRecipe(t, partLoaded, 2, 7)
	if _, err := part.Train(ctx); err != nil {
		t.Fatal(err)
	}
	if err := part.Checkpoint(path); err != nil {
		t.Fatalf("Checkpoint: %v", err)
	}

	resumedLoaded := t34ExternalLoad(t, dir, tokenizer)
	resumed := t34ExternalRecipe(t, resumedLoaded, 2, 99)
	if err := resumed.Restore(path); err != nil {
		t.Fatalf("Restore: %v", err)
	}
	resumedResult, err := resumed.Train(ctx)
	if err != nil {
		t.Fatalf("Train resumed: %v", err)
	}
	if len(resumedResult.EpochResults) != 2 || len(refResult.EpochResults) != 4 {
		t.Fatalf("epoch results resumed=%d ref=%d", len(resumedResult.EpochResults), len(refResult.EpochResults))
	}
	for i := 0; i < 2; i++ {
		got := resumedResult.EpochResults[i].Loss
		want := refResult.EpochResults[2+i].Loss
		diff := math.Abs(got - want)
		t.Logf("epoch %d resumed=%g ref=%g diff=%g", 3+i, got, want, diff)
		if diff > 1e-6 {
			t.Fatalf("loss epoch %d divergen: %g vs %g", 3+i, got, want)
		}
	}
	resumedParams := t34ExternalParam(t, resumedLoaded, "embedding.weight")
	maxDiff := 0.0
	for i := range refParams {
		if d := math.Abs(float64(refParams[i] - resumedParams[i])); d > maxDiff {
			maxDiff = d
		}
	}
	t.Logf("embedding resume maxdiff=%g", maxDiff)
	if maxDiff > 1e-5 {
		t.Fatalf("embedding setelah resume divergen: diff=%g", maxDiff)
	}
}
