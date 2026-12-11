package inference

import (
	"context"
	"encoding/json"
	"errors"
	"os"
	"path/filepath"
	"testing"

	"github.com/adhitiad/gotorch/src/data"
	"github.com/adhitiad/gotorch/src/dtype"
	"github.com/adhitiad/gotorch/src/errs"
	"github.com/adhitiad/gotorch/src/generation"
	"github.com/adhitiad/gotorch/src/interop"
	"github.com/adhitiad/gotorch/src/nn"
	"github.com/adhitiad/gotorch/src/transformer"
)

func writeTextBundle(t *testing.T) (string, *interop.HuggingFacePlan) {
	t.Helper()
	architecture, err := interop.ValidateHuggingFaceArchitecture("llama", "LlamaForCausalLM", dtype.Float32)
	if err != nil {
		t.Fatalf("ValidateHuggingFaceArchitecture: %v", err)
	}
	plan := &interop.HuggingFacePlan{
		Architecture:          architecture,
		DType:                 dtype.Float32,
		VocabularySize:        263,
		ModelDim:              8,
		HiddenDim:             16,
		QueryHeads:            2,
		KeyValueHeads:         1,
		HeadDim:               4,
		Layers:                1,
		MaxPositionEmbeddings: 64,
		RoPETheta:             10000,
		EOS:                   []int64{1},
		DoSample:              false,
		SamplingConfig:        generation.SamplingConfig{Temperature: 1, RepetitionPenalty: 1, Seed: 42},
		MaxNewTokens:          3,
		NumReturnSequences:    1,
	}
	descriptor, ok := transformer.LookupArchitecture("decoder-only", 0)
	if !ok {
		t.Fatal("decoder-only descriptor missing")
	}
	model, err := transformer.NewDecoderOnlyModel("bundle", descriptor, transformer.ModelConfig{
		VocabularySize:  263,
		HiddenDim:       8,
		Layers:          1,
		QueryHeads:      2,
		KeyValueHeads:   1,
		IntermediateDim: 16,
		MaxSeqLen:       64,
		RoPETheta:       10000,
		DType:           dtype.Float32,
		RNG:             nn.NewRNG(1),
	})
	if err != nil {
		t.Fatalf("NewDecoderOnlyModel: %v", err)
	}
	defer model.Close()
	dir := filepath.Join(t.TempDir(), "bundle")
	if _, err := interop.ExportDecoderOnlyModel(plan, model, dir, interop.ExportOptions{Revision: "test-rev"}); err != nil {
		t.Fatalf("ExportDecoderOnlyModel: %v", err)
	}
	return dir, plan
}

func TestLoadTextModelBundleEndToEnd(t *testing.T) {
	dir, plan := writeTextBundle(t)
	bundle, err := LoadTextModelBundle(context.Background(), dir, TextBundleOptions{
		TokenizerAlgorithm: data.TokenizerAlgorithmByte,
		Limits:             TextLimits{MaxBatchSize: 1, MaxPromptTokens: 16, MaxNewTokens: 4, MaxTotalTokens: 32},
	})
	if err != nil {
		t.Fatalf("LoadTextModelBundle: %v", err)
	}
	defer bundle.Close()

	if bundle.Manifest.Revision != "test-rev" {
		t.Fatalf("manifest revision = %q", bundle.Manifest.Revision)
	}
	if bundle.Manifest.Architecture != plan.Architecture.ModelType {
		t.Fatalf("manifest architecture = %q", bundle.Manifest.Architecture)
	}
	if bundle.Plan.MaxNewTokens != 3 || len(bundle.Plan.EOS) != 1 || bundle.Plan.EOS[0] != 1 {
		t.Fatalf("plan not mapped: %+v", bundle.Plan)
	}
	if bundle.Generator.Sampling.Temperature != 0 {
		t.Fatalf("do_sample=false must produce greedy sampling: %+v", bundle.Generator.Sampling)
	}
	if bundle.Generator.Limits.MaxNewTokens != 3 {
		t.Fatalf("MaxNewTokens = %d, want 3", bundle.Generator.Limits.MaxNewTokens)
	}
	if bundle.Generator.Limits.MaxTotalTokens != 32 {
		t.Fatalf("caller limit relaxed: MaxTotalTokens = %d", bundle.Generator.Limits.MaxTotalTokens)
	}

	result, err := bundle.Generator.Generate(context.Background(), TextRequest{Prompt: "hi", MaxNewTokens: 2})
	if err != nil {
		t.Fatalf("Generate: %v", err)
	}
	wantPrompt := []int64{0, 'h' + 7, 'i' + 7, 1}
	if len(result.PromptTokenIDs) != len(wantPrompt) {
		t.Fatalf("prompt ids = %v, want %v", result.PromptTokenIDs, wantPrompt)
	}
	for i := range wantPrompt {
		if result.PromptTokenIDs[i] != wantPrompt[i] {
			t.Fatalf("prompt ids = %v, want %v", result.PromptTokenIDs, wantPrompt)
		}
	}
	if len(result.GeneratedIDs) < 1 || len(result.GeneratedIDs) > 2 {
		t.Fatalf("generated ids = %v, want 1..2 tokens", result.GeneratedIDs)
	}
	if len(result.TokenStrings) != len(result.GeneratedIDs) {
		t.Fatalf("token strings = %d, ids = %d", len(result.TokenStrings), len(result.GeneratedIDs))
	}
	if err := bundle.Close(); err != nil {
		t.Fatalf("second Close: %v", err)
	}
}

func TestTextBundleCachePolicy(t *testing.T) {
	dir, _ := writeTextBundle(t)
	bundle, err := LoadTextModelBundle(context.Background(), dir, TextBundleOptions{
		TokenizerAlgorithm: data.TokenizerAlgorithmByte,
		Limits:             TextLimits{MaxBatchSize: 1, MaxPromptTokens: 16, MaxNewTokens: 4, MaxTotalTokens: 32},
	})
	if err != nil {
		t.Fatalf("LoadTextModelBundle: %v", err)
	}
	defer bundle.Close()

	bundle.Generator.CachePolicy = generation.CachePolicy{Capacity: 8, Eviction: generation.CacheEvictionOldest}
	if _, err := bundle.Generator.Generate(context.Background(), TextRequest{Prompt: "hi"}); !errors.Is(err, errs.ErrUnsupportedOperation) {
		t.Fatalf("evict-oldest error = %v, want ErrUnsupportedOperation", err)
	}

	// Prompt byte-tokenizer "hi" menjadi 4 token (BOS, h, i, EOS). Kapasitas 4
	// cukup untuk prompt, tetapi token baru pertama membutuhkan konteks 5.
	bundle.Generator.CachePolicy = generation.CachePolicy{Capacity: 4, Eviction: generation.CacheEvictionReject}
	if _, err := bundle.Generator.Generate(context.Background(), TextRequest{Prompt: "hi", MaxNewTokens: 2}); !errors.Is(err, errs.ErrResourceExhausted) {
		t.Fatalf("capacity error = %v, want ErrResourceExhausted", err)
	}
}

func TestLoadTextModelBundleRequiresTokenizerAlgorithm(t *testing.T) {
	dir, _ := writeTextBundle(t)
	if _, err := LoadTextModelBundle(context.Background(), dir, TextBundleOptions{}); err == nil {
		t.Fatal("missing tokenizer algorithm must be rejected")
	}
	//lint:ignore SA1012 nil context is the behavior under test (must be rejected)
	if _, err := LoadTextModelBundle(nil, dir, TextBundleOptions{TokenizerAlgorithm: data.TokenizerAlgorithmByte}); err == nil {
		t.Fatal("nil context must be rejected")
	}
	if _, err := LoadTextModelBundle(context.Background(), "", TextBundleOptions{TokenizerAlgorithm: data.TokenizerAlgorithmByte}); err == nil {
		t.Fatal("empty directory must be rejected")
	}
}

func TestLoadTextModelBundleRejectsUndeclaredMode(t *testing.T) {
	dir, _ := writeTextBundle(t)
	manifestPath := filepath.Join(dir, interop.ModelBundleManifestFile)
	raw, err := os.ReadFile(manifestPath)
	if err != nil {
		t.Fatal(err)
	}
	var manifest interop.ModelLoadManifest
	if err := json.Unmarshal(raw, &manifest); err != nil {
		t.Fatal(err)
	}
	manifest.InferenceModes = []string{"metadata-only"}
	updated, err := json.Marshal(manifest)
	if err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(manifestPath, updated, 0o644); err != nil {
		t.Fatal(err)
	}
	_, err = LoadTextModelBundle(context.Background(), dir, TextBundleOptions{TokenizerAlgorithm: data.TokenizerAlgorithmByte})
	if err == nil {
		t.Fatal("bundle without forward mode must be rejected")
	}
	if !errors.Is(err, errs.ErrUnsupportedOperation) {
		t.Fatalf("error = %v, want ErrUnsupportedOperation", err)
	}
}

func TestLoadTextModelBundleQuantizedEndToEnd(t *testing.T) {
	dir, _ := writeTextBundle(t)
	bundle, err := LoadTextModelBundle(context.Background(), dir, TextBundleOptions{
		TokenizerAlgorithm: data.TokenizerAlgorithmByte,
		Limits:             TextLimits{MaxBatchSize: 1, MaxPromptTokens: 16, MaxNewTokens: 4, MaxTotalTokens: 32},
		Quantize:           &transformer.QuantizedLinearConfig{Format: transformer.QuantizedFormatInt8},
	})
	if err != nil {
		t.Fatalf("LoadTextModelBundle quantized: %v", err)
	}
	defer bundle.Close()
	if bundle.Quantization == nil || bundle.Quantization.ReplacedProjectors == 0 {
		t.Fatalf("quantization report missing: %+v", bundle.Quantization)
	}
	if bundle.Quantization.BytesAfter >= bundle.Quantization.BytesBefore {
		t.Fatalf("expected quantized bytes to shrink: %+v", bundle.Quantization)
	}
	result, err := bundle.Generator.Generate(context.Background(), TextRequest{Prompt: "hi", MaxNewTokens: 2})
	if err != nil {
		t.Fatalf("Generate quantized: %v", err)
	}
	if len(result.GeneratedIDs) < 1 {
		t.Fatalf("no generated ids: %+v", result)
	}
}
