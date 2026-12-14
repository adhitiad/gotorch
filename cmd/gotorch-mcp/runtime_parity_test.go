// Package main — uji paritas checkpoint nyata untuk run_bounded_inference
// (TASK_46 T46.5). Uji ini env-gated seperti kualifikasi T30/T32: tanpa
// variabel lingkungan GOTORCH_MCP_TEST_GGUF ia di-skip. Bila diatur, ia
// memuat satu berkas GGUF nyata yang sama melalui (a) jalur MCP
// (loadGGUFBoundedRuntime -> ModelRuntime -> adapter backend) dan
// (b) jalur generator langsung yang sudah ada (ParseGGUFFile ->
// GGUFModelLoader -> GGUFGenerator greedy), lalu menuntut teks dan token
// yang identik. Kedua sisi memakai PackedWeights (jalur packed Q4_0 yang
// terkualifikasi T30/T36): konstruksi skeleton eager pada mesin yang sarat
// proses lain terbukti OOM/timeout pada run pertama, sedangkan generasi
// dense yang mendasarinya tetap dibuktikan oleh kualifikasi T30. Tidak ada
// klaim kecepatan yang dibandingkan.
package main

import (
	"context"
	"os"
	"testing"
	"time"

	"github.com/adhitiad/gotorch/src/generation"
	"github.com/adhitiad/gotorch/src/inference"
	"github.com/adhitiad/gotorch/src/interop"
	"github.com/adhitiad/gotorch/src/registry"
)

const realGGUFParityEnv = "GOTORCH_MCP_TEST_GGUF"

func TestMCPInferenceRealGGUFParity(t *testing.T) {
	artifactPath := os.Getenv(realGGUFParityEnv)
	if artifactPath == "" {
		t.Skipf("skipping real-checkpoint parity: set %s to a pinned redistributable GGUF file", realGGUFParityEnv)
	}
	if info, err := os.Stat(artifactPath); err != nil || info.IsDir() {
		t.Fatalf("real GGUF fixture %s is not a file: %v", realGGUFParityEnv, err)
	}
	const prompt = "The capital of France is"
	const maxOutputTokens = 8
	ctx, cancel := context.WithTimeout(context.Background(), 15*time.Minute)
	defer cancel()

	entry := registry.Entry{Name: "qwen-a", Version: "1.0.0", Revision: "abc123"}
	tool := ToolPolicy{MaxInputBytes: 8192, MaxOutputTokens: maxOutputTokens, MaxContextTokens: 8192}
	concurrency := ConcurrencyConfig{MaxInFlight: 1, MaxQueueDepth: 0}

	// Jalur MCP: pemuatan startup yang sama dengan produksi, lalu satu
	// panggilan terbatasi melalui manajer alias -> ModelRuntime.
	mcpRuntime, err := loadGGUFBoundedRuntime(ctx, entry, artifactPath, tool, concurrency, inference.LoadOptions{PackedWeights: true})
	if err != nil {
		t.Fatalf("MCP-side loadGGUFBoundedRuntime: %v", err)
	}
	models := NewBoundedInferenceModels()
	models.Add("qwen-05b", mcpRuntime)
	mcpOutput, _, err := models.Run(ctx, "qwen-05b", boundedGenerateInput{Prompt: prompt, MaxOutputTokens: maxOutputTokens})
	if err != nil {
		t.Fatalf("MCP-side bounded inference: %v", err)
	}
	if err := models.Close(context.Background()); err != nil {
		t.Fatalf("MCP-side models Close: %v", err)
	}

	// Jalur langsung existing (di luar MCP): muat ulang berkas yang sama.
	directText, directTokens := directGGUFGenerate(t, ctx, artifactPath, prompt, maxOutputTokens)
	if mcpOutput.Text != directText {
		t.Fatalf("parity mismatch:\n MCP:    %q\n direct: %q", mcpOutput.Text, directText)
	}
	if mcpOutput.TokensGenerated != len(directTokens) {
		t.Fatalf("token count mismatch: MCP=%d direct=%d", mcpOutput.TokensGenerated, len(directTokens))
	}
	t.Logf("real GGUF parity holds (%d tokens): %q", len(directTokens), directText)
}

// directGGUFGenerate menjalankan jalur generator existing tanpa MCP untuk
// pembanding paritas. Sampling greedy menangkap determinisme yang sama
// dengan adapter backend MCP.
func directGGUFGenerate(t *testing.T, ctx context.Context, artifactPath string, prompt string, maxOutputTokens int) (string, []int64) {
	t.Helper()
	file, err := interop.ParseGGUFFile(artifactPath, interop.DefaultGGUFLimits())
	if err != nil {
		t.Fatalf("direct ParseGGUFFile: %v", err)
	}
	defer file.Close()
	tensorInfos := make([]inference.TensorInfo, 0, len(file.TensorNames()))
	for _, name := range file.TensorNames() {
		info, ok := file.Tensor(name)
		if !ok {
			t.Fatalf("direct: tensor %q not found", name)
		}
		dimensions := make([]int64, len(info.Dimensions))
		for i, dimension := range info.Dimensions {
			dimensions[i] = int64(dimension)
		}
		tensorInfos = append(tensorInfos, inference.TensorInfo{
			Name: name, DType: "F32", Dimensions: dimensions, ByteSize: info.ByteSize, QuantType: "none",
		})
	}
	artifact := &inference.ModelArtifact{Format: inference.ModelFormatGGUF, Path: artifactPath, TensorInfos: tensorInfos}
	loader, err := inference.NewGGUFModelLoader(artifact, file, inference.LoadOptions{StrictWeights: true, PackedWeights: true})
	if err != nil {
		t.Fatalf("direct NewGGUFModelLoader: %v", err)
	}
	model, err := loader.Load(ctx)
	if err != nil {
		t.Fatalf("direct loader.Load: %v", err)
	}
	defer model.Close(ctx)
	tokenizer := model.Tokenizer()
	if tokenizer == nil {
		t.Fatal("direct: model has no bound tokenizer")
	}
	totalTokens := 8192
	descriptor := model.Descriptor()
	if descriptor.ContextLimit > 0 && descriptor.ContextLimit < int64(totalTokens) {
		totalTokens = int(descriptor.ContextLimit)
	}
	if descriptor.MaxPositionEmbeddings > 0 && descriptor.MaxPositionEmbeddings < int64(totalTokens) {
		totalTokens = int(descriptor.MaxPositionEmbeddings)
	}
	generator, err := inference.NewGGUFGenerator(model, tokenizer, inference.GGUFGeneratorOptions{
		Limits: inference.TextLimits{
			MaxBatchSize:    1,
			MaxPromptTokens: totalTokens,
			MaxNewTokens:    maxOutputTokens,
			MaxTotalTokens:  totalTokens,
		},
		Sampling: generation.SamplingConfig{Temperature: 0, RepetitionPenalty: 1.0, Seed: 42},
	})
	if err != nil {
		t.Fatalf("direct NewGGUFGenerator: %v", err)
	}
	result, err := generator.Generate(ctx, prompt)
	if err != nil {
		t.Fatalf("direct Generate: %v", err)
	}
	return result.Text, result.GeneratedIDs
}
