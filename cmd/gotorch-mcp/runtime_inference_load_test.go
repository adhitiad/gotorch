// Package main — uji adapter backend GGUF, estimasi workspace, resolusi
// jalur tertahan, dan pemuatan startup fail-closed (TASK_46 T46.3). Pemuatan
// GGUF nyata yang sukses tetap diverifikasi oleh suite src/inference dan
// cmd/gguf; berkas ini membuktikan wiring MCP, containment, dan penolakan
// fail-closed tanpa drift model nyata.
package main

import (
	"context"
	"errors"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/adhitiad/gotorch/src/data"
	"github.com/adhitiad/gotorch/src/errs"
	"github.com/adhitiad/gotorch/src/inference"
	"github.com/adhitiad/gotorch/src/registry"
)

// fakeLoadedModel adalah inference.LoadedModel minimal untuk uji adapter.
type fakeLoadedModel struct{ descriptor *inference.ModelDescriptor }

func (m fakeLoadedModel) Descriptor() *inference.ModelDescriptor {
	if m.descriptor != nil {
		return m.descriptor
	}
	return testModelDescriptor()
}
func (m fakeLoadedModel) Manifest() *inference.ModelManifest {
	return &inference.ModelManifest{Architecture: "llama", DescriptorID: "llama", DescriptorVersion: 1, InferenceModes: []string{"generate"}}
}
func (m fakeLoadedModel) Tokenizer() data.Tokenizer { return nil }
func (m fakeLoadedModel) Forward(_ context.Context, _ []int64, _ any) (any, any, error) {
	return nil, nil, nil
}
func (m fakeLoadedModel) Close(_ context.Context) error { return nil }

func testModelDescriptor() *inference.ModelDescriptor {
	return &inference.ModelDescriptor{
		ID: "llama", Version: 1, Kind: "decoder-only", Format: inference.ModelFormatGGUF,
		QuantType: "none", DType: "float32", VocabularySize: 32000, HiddenSize: 512,
		Layers: 2, QueryHeads: 8, KeyValueHeads: 4, MaxPositionEmbeddings: 4096,
		ContextLimit: 4096,
	}
}

func TestGGUFTextBackendGenerateFuncMapping(t *testing.T) {
	var sawMaxTokens int
	backend := &ggufTextBackend{
		model:  fakeLoadedModel{},
		limits: inference.TextLimits{MaxBatchSize: 1, MaxPromptTokens: 128, MaxNewTokens: 16, MaxTotalTokens: 128},
		generate: func(_ context.Context, prompt string, maxOutputTokens int) (*inference.TextResult, error) {
			sawMaxTokens = maxOutputTokens
			return &inference.TextResult{Text: "ok: " + prompt, GeneratedIDs: []int64{1, 2, 3}}, nil
		},
	}
	if err := backend.Validate(context.Background()); err != nil {
		t.Fatalf("Validate with bound model: %v", err)
	}
	output, err := backend.Infer(context.Background(), boundedGenerateInput{Prompt: "hi", MaxOutputTokens: 5})
	if err != nil {
		t.Fatalf("Infer: %v", err)
	}
	generated, ok := output.(boundedGenerateOutput)
	if !ok || generated.Text != "ok: hi" || generated.TokensGenerated != 3 || sawMaxTokens != 5 {
		t.Fatalf("unexpected adapter output: %v sawMax=%d", output, sawMaxTokens)
	}
	if _, err := backend.Infer(context.Background(), "not-an-input"); err == nil {
		t.Fatal("wrong input type must fail")
	}
	if _, err := backend.Infer(context.Background(), boundedGenerateInput{Prompt: "hi", MaxOutputTokens: 17}); err == nil {
		t.Fatal("max_output_tokens above backend limit must fail")
	}
	if _, err := backend.Infer(context.Background(), boundedGenerateInput{Prompt: "", MaxOutputTokens: 1}); err == nil {
		t.Fatal("empty prompt must fail")
	}
	var empty ggufTextBackend
	if err := empty.Validate(context.Background()); err == nil {
		t.Fatal("backend without model must fail validation")
	}
}

func TestEstimateWorkspaceBytes(t *testing.T) {
	workspace, err := estimateWorkspaceBytes(testModelDescriptor(), 128, 1024)
	if err != nil {
		t.Fatal(err)
	}
	// layers(2) * kvHeads(4) * headDim(64) * ctx(128) * 8 (K+V F32) = 524288
	// + input staging 1024 + output staging 128*16=2048.
	if workspace != 527360 {
		t.Fatalf("workspace=%d, want 527360", workspace)
	}
	overflowDescriptor := testModelDescriptor()
	overflowDescriptor.Layers = 1 << 62
	if _, err := estimateWorkspaceBytes(overflowDescriptor, 128, 0); err == nil || !errors.Is(err, errs.ErrShapeOverflow) {
		t.Fatalf("overflow workspace must fail with ErrShapeOverflow, got %v", err)
	}
	if _, err := estimateWorkspaceBytes(nil, 128, 0); err == nil {
		t.Fatal("nil descriptor must fail")
	}
	if _, err := estimateWorkspaceBytes(testModelDescriptor(), 0, 0); err == nil {
		t.Fatal("zero context must fail")
	}
}

func writeEmptyFile(t *testing.T, path string) {
	t.Helper()
	if err := os.MkdirAll(filepath.Dir(path), 0o755); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(path, []byte("x"), 0o600); err != nil {
		t.Fatal(err)
	}
}

func TestContainedGGUFArtifactPath(t *testing.T) {
	registryDir := t.TempDir()
	artifactPath := filepath.Join(registryDir, "models", "qwen-a", "model.gguf")
	writeEmptyFile(t, artifactPath)
	entry := registry.Entry{
		Name: "qwen-a", Directory: "models/qwen-a",
		Artifacts: []registry.Artifact{{Path: "model.gguf"}},
	}
	resolved, ok := containedGGUFArtifactPath(registryDir, entry)
	if !ok || filepath.Base(resolved) != "model.gguf" {
		t.Fatalf("contained artifact must resolve, got (%q, %v)", resolved, ok)
	}
	escapeDirectory := entry
	escapeDirectory.Directory = "../evil"
	if _, ok := containedGGUFArtifactPath(registryDir, escapeDirectory); ok {
		t.Fatal("directory escape must be rejected")
	}
	escapeArtifact := entry
	escapeArtifact.Artifacts = []registry.Artifact{{Path: "../escape.gguf"}}
	if _, ok := containedGGUFArtifactPath(registryDir, escapeArtifact); ok {
		t.Fatal("artifact escape must be rejected")
	}
	noGGUF := entry
	noGGUF.Artifacts = []registry.Artifact{{Path: "model.safetensors"}}
	if _, ok := containedGGUFArtifactPath(registryDir, noGGUF); ok {
		t.Fatal("non-GGUF artifact must not resolve for GGUF loader")
	}
	outside := filepath.Join(t.TempDir(), "outside.gguf")
	writeEmptyFile(t, outside)
	linkPath := filepath.Join(registryDir, "models", "qwen-a", "link.gguf")
	if err := os.Symlink(outside, linkPath); err == nil {
		linkEntry := entry
		linkEntry.Artifacts = []registry.Artifact{{Path: "link.gguf"}}
		if _, ok := containedGGUFArtifactPath(registryDir, linkEntry); ok {
			t.Fatal("symlink escape must be rejected")
		}
	} else {
		t.Logf("symlink unavailable in this environment (skipped): %v", err)
	}
}

func TestAttachBoundedInferenceModelsDegradedFailClosed(t *testing.T) {
	policy := inferenceTestPolicy(t, nil)
	reg := registry.NewRegistry()
	entry := registry.Entry{
		Name: "qwen-a", Version: "1.0.0", Directory: "models/qwen-a", Description: "Qwen test model",
		Revision: "abc123", Architecture: "llama", Tokenizer: "byte-bpe", DType: "float32",
		ArtifactFormat: "gguf",
		Artifacts:      []registry.Artifact{{Path: "model.gguf", Digest: strings.Repeat("a", 64)}},
	}
	if err := reg.Add(entry); err != nil {
		t.Fatal(err)
	}
	source := &RegistryRuntimeSource{Policy: policy, Registry: reg}
	models, degraded, err := attachBoundedInferenceModels(policy, source, reg, t.TempDir())
	if err != nil {
		t.Fatalf("attach: %v", err)
	}
	if models != nil {
		t.Fatal("missing artifact file must not bind any model")
	}
	foundQwen := false
	for _, item := range degraded {
		if strings.HasPrefix(item, "qwen-05b:") {
			foundQwen = true
		}
		if strings.Contains(item, "/") && !strings.Contains(item, ": ") {
			t.Fatalf("degraded entries must not leak paths: %q", item)
		}
	}
	if !foundQwen {
		t.Fatalf("qwen alias must be reported degraded, got %v", degraded)
	}
	if source.ReadyFn != nil {
		t.Fatal("ReadyFn must stay unset when no model loaded")
	}

	disabledToolPolicy := inferenceTestPolicy(t, func(config *RuntimeToolsConfig) {
		for i := range config.ToolPolicies {
			if config.ToolPolicies[i].Name == "run_bounded_inference" {
				config.ToolPolicies[i].Enabled = false
			}
		}
	})
	models, degraded, err = attachBoundedInferenceModels(disabledToolPolicy, source, reg, t.TempDir())
	if err != nil || models != nil || len(degraded) != 0 {
		t.Fatalf("disabled inference tool must skip loading entirely: models=%v degraded=%v err=%v", models, degraded, err)
	}
}
