package training_test

import (
	"context"
	"crypto/sha256"
	"encoding/hex"
	"io"
	"math"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/adhitiad/gotorch/src/data"
	"github.com/adhitiad/gotorch/src/interop"
	"github.com/adhitiad/gotorch/src/tensor"
	"github.com/adhitiad/gotorch/src/training"
)

// Kualifikasi tier nyata T34.5 untuk HuggingFaceTB/SmolLM2-135M-Instruct
// terpin (digest sama dengan kualifikasi TASK_32 di src/interop).
// Env-gated: atur GOTORCH_SMOLLM2_CHECKPOINT_DIR ke snapshot terpin;
// tanpa itu test dilewati dan CI tidak mengunduh checkpoint. Cakupan
// dibatasi pada dua langkah SGD atas satu record agar beban memori/
// waktu tetap kecil pada mesin maintainer.
const t34SmolRevision = "83212e1e2b3cfd6958f3707877bb878945dea8ee"

var t34SmolDigests = map[string]string{
	"config.json":             "8eb740e8bbe4cff95ea7b4588d17a2432deb16e8075bc5828ff7ba9be94d982a",
	"generation_config.json":  "87b916edaaab66b3899b9d0dd0752727dff6666686da0504d89ae0a6e055a013",
	"merges.txt":              "0b54e8aa4e53d5383e2e4bc635a56b43f9647f7b13832d5d9ecd8f82dac4f510",
	"model.safetensors":       "5af571cbf074e6d21a03528d2330792e532ca608f24ac70a143f6b369968ab8c",
	"special_tokens_map.json": "2b7379f3ae813529281a5c602bc5a11c1d4e0a99107aaa597fe936c1e813ca52",
	"tokenizer.json":          "9ca9acddb6525a194ec8ac7a87f24fbba7232a9a15ffa1af0c1224fcd888e47c",
	"tokenizer_config.json":   "4ec77d44f62efeb38d7e044a1db318f6a939438425312dfa333b8382dbad98df",
	"vocab.json":              "82b84012e3add4d01d12ba14442026e49b8cbbaead1f79ecf3d919784f82dc79",
}

func t34SmolDigest(t *testing.T, path string) string {
	t.Helper()
	file, err := os.Open(path)
	if err != nil {
		t.Fatalf("digest %s: %v", path, err)
	}
	defer file.Close()
	hash := sha256.New()
	if _, err := io.Copy(hash, file); err != nil {
		t.Fatal(err)
	}
	return hex.EncodeToString(hash.Sum(nil))
}

func TestT34SmolLM2PinnedTrainingQualification(t *testing.T) {
	dir := os.Getenv("GOTORCH_SMOLLM2_CHECKPOINT_DIR")
	if dir == "" {
		t.Skip("GOTORCH_SMOLLM2_CHECKPOINT_DIR not set; pinned SmolLM2 SFT qualification skipped")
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
	buildRecipe := func(loaded *interop.LoadedCheckpointModel) *training.LoadedModelRecipe {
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
		recipe, err := training.NewLoadedModelRecipe(cfg, loaded.Model, tokenizer, loader, sampler, training.LoadedModelIdentity{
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
	recipe := buildRecipe(loaded)
	before := sampleEmbedding(loaded)
	evalBefore, err := recipe.Evaluate(ctx)
	if err != nil {
		t.Fatalf("Evaluate before: %v", err)
	}
	result, err := recipe.Train(ctx)
	if err != nil {
		t.Fatalf("Train pinned: %v", err)
	}
	for i, epoch := range result.EpochResults {
		if math.IsNaN(epoch.Loss) || math.IsInf(epoch.Loss, 0) {
			t.Fatalf("epoch %d loss non-finite: %g", i, epoch.Loss)
		}
		t.Logf("epoch %d loss=%g", epoch.Epoch, epoch.Loss)
	}
	after := sampleEmbedding(loaded)
	changed := false
	for i := range before {
		if before[i] != after[i] {
			changed = true
		}
	}
	if !changed {
		t.Fatal("embedding sampel tidak berubah setelah dua langkah SGD")
	}
	evalAfter, err := recipe.Evaluate(ctx)
	if err != nil {
		t.Fatalf("Evaluate after: %v", err)
	}
	t.Logf("eval before=%g after=%g", evalBefore.Loss, evalAfter.Loss)

	path := filepath.Join(t.TempDir(), "smol-sft.bin")
	if err := recipe.Checkpoint(path); err != nil {
		t.Fatalf("Checkpoint pinned: %v", err)
	}
	loaded2 := loadModel()
	recipe2 := buildRecipe(loaded2)
	if err := recipe2.Restore(path); err != nil {
		t.Fatalf("Restore pinned: %v", err)
	}
	evalRestored, err := recipe2.Evaluate(ctx)
	if err != nil {
		t.Fatalf("Evaluate restored: %v", err)
	}
	if diff := math.Abs(evalRestored.Loss - evalAfter.Loss); diff > 1e-6 {
		t.Fatalf("eval setelah restore divergen: %g vs %g (diff %g)", evalRestored.Loss, evalAfter.Loss, diff)
	}
}
