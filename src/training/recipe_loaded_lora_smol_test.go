package training_test

import (
	"context"
	"math"
	"os"
	"path/filepath"
	"strings"
	"testing"
	"time"

	"github.com/adhitiad/gotorch/src/data"
	"github.com/adhitiad/gotorch/src/dtype"
	"github.com/adhitiad/gotorch/src/interop"
	"github.com/adhitiad/gotorch/src/nn"
	"github.com/adhitiad/gotorch/src/peft"
	"github.com/adhitiad/gotorch/src/tensor"
	"github.com/adhitiad/gotorch/src/training"
)

// Kualifikasi tier nyata T35.5 untuk HuggingFaceTB/SmolLM2-135M-Instruct
// terpin (digest dan revisi sama dengan kualifikasi TASK_32/TASK_34).
// Env-gated: GOTORCH_SMOLLM2_CHECKPOINT_DIR; tanpa itu test dilewati.
// Cakupan dibatasi dua epoch SGD atas satu record: backward tetap
// melewati model penuh yang beku (biaya sama seperti satu langkah
// training biasa), tetapi hanya adapter q+v yang diperbarui.
func TestT35SmolLM2PinnedLoRAQualification(t *testing.T) {
	dir := os.Getenv("GOTORCH_SMOLLM2_CHECKPOINT_DIR")
	if dir == "" {
		t.Skip("GOTORCH_SMOLLM2_CHECKPOINT_DIR not set; pinned SmolLM2 LoRA qualification skipped")
	}
	for name, want := range t34SmolDigests {
		if got := t34SmolDigest(t, filepath.Join(dir, name)); got != want {
			t.Fatalf("digest %s = %s, want pinned %s", name, got, want)
		}
	}
	ctx := context.Background()
	config, err := interop.ReadHuggingFaceConfigFile(filepath.Join(dir, "config.json"), interop.DefaultHuggingFaceLimits())
	if err != nil {
		t.Fatalf("read pinned config: %v", err)
	}
	generation, err := interop.ReadHuggingFaceGenerationFile(filepath.Join(dir, "generation_config.json"), interop.DefaultHuggingFaceLimits())
	if err != nil {
		t.Fatalf("read pinned generation config: %v", err)
	}
	plan, err := interop.ResolveHuggingFacePlan(config, generation)
	if err != nil {
		t.Fatalf("resolve pinned plan: %v", err)
	}
	tokenizerPath := os.Getenv("GOTORCH_SMOLLM2_TOKENIZER_JSON")
	if tokenizerPath == "" {
		tokenizerPath = filepath.Join(dir, "tokenizer.json")
	}
	tokenizer, err := data.LoadHuggingFaceByteLevelTokenizerFile(tokenizerPath)
	if err != nil {
		t.Fatalf("load pinned tokenizer: %v", err)
	}
	tokenText := func(ids []int64, fallback string) string {
		if len(ids) == 0 {
			return fallback
		}
		if text := tokenizer.Token(ids[0]); text != "" {
			return text
		}
		return fallback
	}
	startToken := tokenText(plan.BOS, "<|im_start|>")
	eosToken := tokenText(plan.EOS, "<|im_end|>")
	padToken := tokenText(plan.PAD, eosToken)

	loadModel := func() *interop.LoadedCheckpointModel {
		loaded, err := interop.LoadExecutableHuggingFaceCheckpoint(ctx, plan, dir, tokenizer, t34SmolRevision, interop.ModelBuildOptions{})
		if err != nil {
			t.Fatalf("load pinned checkpoint: %v", err)
		}
		t.Cleanup(func() { _ = loaded.Model.Close() })
		return loaded
	}
	inject := func(loaded *interop.LoadedCheckpointModel) *peft.Adapter {
		adapter, err := peft.NewAdapter("t35smol")
		if err != nil {
			t.Fatal(err)
		}
		t.Cleanup(func() { _ = adapter.Close() })
		if _, err := peft.InjectLoRAIntoDecoderOnly(loaded.Model, adapter, peft.InjectLoRAOptions{
			Rank: 4, Alpha: 8, DType: dtype.Float32, RNG: nn.NewRNG(11),
		}); err != nil {
			t.Fatalf("InjectLoRA SmolLM2: %v", err)
		}
		return adapter
	}
	buildRecipe := func(loaded *interop.LoadedCheckpointModel, adapter *peft.Adapter) *training.LoadedModelRecipe {
		jsonl := "{\"instruction\":\"Say the number one.\",\"input\":\"\",\"output\":\"One.\"}\n"
		dataset, err := data.NewSourceDataset(ctx, data.NewJSONLSourceFromReader(strings.NewReader(jsonl)), 10)
		if err != nil {
			t.Fatal(err)
		}
		t.Cleanup(func() { _ = dataset.Close() })
		tmpl, ok := data.LookupChatTemplate("chatml/1")
		if !ok {
			t.Fatal("chatml/1 tidak ditemukan")
		}
		collate, err := data.NewInstructionCollateWithConfig(tokenizer, data.InstructionCollateConfig{
			MaxLen: 128, Truncate: data.TruncateNone, Template: tmpl,
			TokenizerRevision: t34SmolRevision, StartToken: startToken,
			EOSToken: eosToken, PadToken: padToken,
		})
		if err != nil {
			t.Fatal(err)
		}
		sampler, err := data.NewSequentialSampler(1)
		if err != nil {
			t.Fatal(err)
		}
		batcher, err := data.NewBatcher(1, data.KeepLast, collate.Collate)
		if err != nil {
			t.Fatal(err)
		}
		loader, err := data.NewDataLoader(batcher, dataset, sampler, 1, 0)
		if err != nil {
			t.Fatal(err)
		}
		cfg := training.DefaultRecipeConfig()
		cfg.Epochs = 2
		cfg.Seed = 7
		cfg.LearningRate = 0.005
		cfg.Optimizer = "sgd"
		cfg.Scheduler = "constant"
		cfg.GradientAccumulationSteps = 1
		cfg.GradientClipNorm = 1.0
		recipe, err := training.NewLoadedModelRecipeWithAdapter(cfg, loaded.Model, adapter, tokenizer, loader, sampler, training.LoadedModelIdentity{
			SourceRevision:    t34SmolRevision,
			TokenizerRevision: t34SmolRevision,
			TemplateVersion:   "chatml/1",
		}, nil)
		if err != nil {
			t.Fatal(err)
		}
		t.Cleanup(func() { _ = recipe.Close() })
		return recipe
	}
	sampleEmbedding := func(loaded *interop.LoadedCheckpointModel) []float32 {
		values, err := tensor.Read[float32](loaded.Model.Embedding.Weight.Value())
		if err != nil {
			t.Fatal(err)
		}
		indices := []int{0, 1000, 123456}
		samples := make([]float32, len(indices))
		for i, idx := range indices {
			samples[i] = values[idx]
		}
		return samples
	}

	loaded := loadModel()
	adapter := inject(loaded)
	recipe := buildRecipe(loaded, adapter)
	before := sampleEmbedding(loaded)
	bBefore, err := tensor.Read[float32](adapter.Wrappers()[0].B.Value())
	if err != nil {
		t.Fatal(err)
	}
	evalBefore, err := recipe.Evaluate(ctx)
	if err != nil {
		t.Fatalf("Evaluate before: %v", err)
	}
	start := time.Now()
	result, err := recipe.Train(ctx)
	trainElapsed := time.Since(start)
	if err != nil {
		t.Fatalf("Train pinned LoRA: %v", err)
	}
	for _, epoch := range result.EpochResults {
		if math.IsNaN(epoch.Loss) || math.IsInf(epoch.Loss, 0) {
			t.Fatalf("epoch %d loss non-finite: %g", epoch.Epoch, epoch.Loss)
		}
		t.Logf("epoch %d loss=%g", epoch.Epoch, epoch.Loss)
	}
	after := sampleEmbedding(loaded)
	for i := range before {
		if before[i] != after[i] {
			t.Fatalf("embedding beku berubah pada training LoRA [%d]", i)
		}
	}
	bAfter, err := tensor.Read[float32](adapter.Wrappers()[0].B.Value())
	if err != nil {
		t.Fatal(err)
	}
	bChanged := false
	for i := range bBefore {
		if bBefore[i] != bAfter[i] {
			bChanged = true
		}
	}
	if !bChanged {
		t.Fatal("B adapter SmolLM2 tidak berubah setelah training")
	}
	evalAfter, err := recipe.Evaluate(ctx)
	if err != nil {
		t.Fatalf("Evaluate after: %v", err)
	}
	t.Logf("eval before=%g after=%g trainElapsed=%s", evalBefore.Loss, evalAfter.Loss, trainElapsed)

	identity := peft.AdapterFileIdentity{
		BaseModelID: "HuggingFaceTB/SmolLM2-135M-Instruct", BaseModelRevision: t34SmolRevision, Architecture: "llama",
	}
	adapterPath := filepath.Join(t.TempDir(), "smol-lora.gtadapter")
	if err := peft.SaveAdapterFile(adapterPath, adapter, identity); err != nil {
		t.Fatalf("SaveAdapterFile pinned: %v", err)
	}
	if stat, err := os.Stat(adapterPath); err != nil {
		t.Fatal(err)
	} else {
		t.Logf("adapterFileBytes=%d", stat.Size())
	}
	checkpointPath := filepath.Join(t.TempDir(), "smol-lora-checkpoint.bin")
	if err := recipe.Checkpoint(checkpointPath); err != nil {
		t.Fatalf("Checkpoint pinned: %v", err)
	}

	loaded2 := loadModel()
	adapter2 := inject(loaded2)
	if _, err := peft.LoadAdapterFile(adapterPath, adapter2, identity); err != nil {
		t.Fatalf("LoadAdapterFile pinned: %v", err)
	}
	recipe2 := buildRecipe(loaded2, adapter2)
	evalLoaded, err := recipe2.Evaluate(ctx)
	if err != nil {
		t.Fatalf("Evaluate setelah load adapter: %v", err)
	}
	if diff := math.Abs(evalLoaded.Loss - evalAfter.Loss); diff > 1e-6 {
		t.Fatalf("eval setelah load adapter divergen: %g vs %g (diff %g)", evalLoaded.Loss, evalAfter.Loss, diff)
	}
	if err := recipe2.Restore(checkpointPath); err != nil {
		t.Fatalf("Restore checkpoint pinned: %v", err)
	}
	evalRestored, err := recipe2.Evaluate(ctx)
	if err != nil {
		t.Fatalf("Evaluate setelah restore: %v", err)
	}
	if diff := math.Abs(evalRestored.Loss - evalAfter.Loss); diff > 1e-6 {
		t.Fatalf("eval setelah restore divergen: %g vs %g (diff %g)", evalRestored.Loss, evalAfter.Loss, diff)
	}
	t.Logf("evalLoaded=%g evalRestored=%g", evalLoaded.Loss, evalRestored.Loss)
}
