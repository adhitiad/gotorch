package inspect_test

import (
	"errors"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/adhitiad/gotorch/src/errs"
	"github.com/adhitiad/gotorch/src/inspect"
	"github.com/adhitiad/gotorch/src/interop"
)

const testConfigJSON = `{
  "model_type": "llama",
  "architectures": ["LlamaForCausalLM"],
  "torch_dtype": "float16",
  "vocab_size": 32000,
  "hidden_size": 4096,
  "intermediate_size": 11008,
  "num_hidden_layers": 32,
  "num_attention_heads": 32,
  "num_key_value_heads": 8,
  "max_position_embeddings": 4096,
  "hidden_act": "silu",
  "rms_norm_eps": 1e-5,
  "rope_theta": 10000,
  "bos_token_id": 1,
  "eos_token_id": 2,
  "pad_token_id": 0,
  "tie_word_embeddings": false,
  "use_cache": true,
  "transformers_version": "4.40.0"
}`

const testGenerationJSON = `{
  "bos_token_id": 1,
  "eos_token_id": [2, 3],
  "pad_token_id": 0,
  "max_length": 2048,
  "max_new_tokens": 128,
  "do_sample": true,
  "temperature": 0.8,
  "top_k": 50,
  "top_p": 0.9,
  "repetition_penalty": 1.1,
  "num_return_sequences": 1,
  "transformers_version": "4.40.0"
}`

const testManifestJSON = `{
  "manifest_version": 1,
  "matrix_version": 2,
  "architecture": "llama",
  "status": "experimental",
  "config": {"format": "huggingface", "version": 1},
  "tokenizer": {
    "format": "huggingface",
    "assets": ["added_tokens.json", "special_tokens_map.json", "tokenizer_config.json", "vocab.json"]
  },
  "weights": {"format": "safetensors", "layout": "sharded", "index_version": 1},
  "dtypes": [
    {"format": "huggingface", "name": "float16"},
    {"format": "onnx", "name": "FLOAT"},
    {"format": "safetensors", "name": "F16"}
  ],
  "operations": [{"name": "Add", "opset": 13}],
  "parity": {"config": false, "tokenizer": false, "weights": false, "dtype": false, "inference": false},
  "fixtures": []
}`

const testIndexJSON = `{"metadata": {"total_size": 16}, "weight_map": {"layer.0.weight": "model.safetensors"}}`

func writeTestFile(t *testing.T, dir, name, content string) {
	t.Helper()
	if err := os.WriteFile(filepath.Join(dir, name), []byte(content), 0o600); err != nil {
		t.Fatalf("write %s: %v", name, err)
	}
}

func writeCompleteModel(t *testing.T) string {
	t.Helper()
	dir := t.TempDir()
	writeTestFile(t, dir, interop.HuggingFaceConfigFileName, testConfigJSON)
	writeTestFile(t, dir, interop.HuggingFaceGenerationFileName, testGenerationJSON)
	writeTestFile(t, dir, interop.ManifestFileName, testManifestJSON)
	writeTestFile(t, dir, interop.SafetensorsIndexFileName, testIndexJSON)
	return dir
}

func hasProblem(info inspect.ModelInfo, code string) bool {
	for _, problem := range info.Problems {
		if problem.Code == code {
			return true
		}
	}
	return false
}

func TestEnvironment(t *testing.T) {
	info := inspect.Environment()
	if info.GoTorchVersion == "" || info.GoVersion == "" || info.OS == "" || info.Arch == "" {
		t.Fatalf("incomplete environment: %+v", info)
	}
	if info.Compatibility.Version != interop.CompatibilityMatrixVersion {
		t.Fatalf("matrix version = %d", info.Compatibility.Version)
	}
	if info.CPU.Features == nil {
		t.Fatal("CPU features should be an empty slice, not nil")
	}
	for i := 1; i < len(info.Problems); i++ {
		if info.Problems[i-1].Code > info.Problems[i].Code {
			t.Fatalf("problems are not sorted: %+v", info.Problems)
		}
	}
}

func TestModel(t *testing.T) {
	info, err := inspect.Model(writeCompleteModel(t), inspect.DefaultLimits())
	if err != nil {
		t.Fatalf("Model: %v", err)
	}
	if info.Config == nil || info.Config.ModelType != "llama" || info.Config.GoTorchArch == "" {
		t.Fatalf("config = %+v", info.Config)
	}
	if info.Config.Status != "experimental" || info.Config.DType != "float16" {
		t.Fatalf("config status/dtype = %q/%q", info.Config.Status, info.Config.DType)
	}
	if info.Generation == nil || info.Generation.MaxNewTokens != 128 || len(info.Generation.EOS) != 2 {
		t.Fatalf("generation = %+v", info.Generation)
	}
	if info.Manifest == nil || info.Manifest.Architecture != "llama" || !info.Manifest.Verified {
		t.Fatalf("manifest = %+v", info.Manifest)
	}
	if len(info.Manifest.Operations) != 1 || info.Manifest.Operations[0] != "Add" {
		t.Fatalf("operations = %v", info.Manifest.Operations)
	}
	if info.Weights == nil || info.Weights.Layout != "sharded" || info.Weights.WeightCount != 1 {
		t.Fatalf("weights = %+v", info.Weights)
	}
	if len(info.Problems) != 0 {
		t.Fatalf("problems = %+v", info.Problems)
	}
}

func TestModelMissingFiles(t *testing.T) {
	info, err := inspect.Model(t.TempDir(), inspect.DefaultLimits())
	if err != nil {
		t.Fatalf("Model: %v", err)
	}
	for _, code := range []string{
		inspect.ProblemMissingConfig, inspect.ProblemMissingManifest, inspect.ProblemMissingWeights,
	} {
		if !hasProblem(info, code) {
			t.Fatalf("missing problem %q in %+v", code, info.Problems)
		}
	}
}

func TestModelPlannedArchitecture(t *testing.T) {
	dir := writeCompleteModel(t)
	content := strings.NewReplacer(
		`"llama"`, `"bert"`, `"LlamaForCausalLM"`, `"BertModel"`, `"silu"`, `"gelu"`,
	).Replace(testConfigJSON)
	writeTestFile(t, dir, interop.HuggingFaceConfigFileName, content)
	if _, err := inspect.Model(dir, inspect.DefaultLimits()); !errors.Is(err, errs.ErrUnsupportedOperation) {
		t.Fatalf("Model error = %v; want ErrUnsupportedOperation", err)
	}
}

func TestModelManifestFixtureProblem(t *testing.T) {
	dir := writeCompleteModel(t)
	content := strings.Replace(testManifestJSON, `"config": false`, `"config": true`, 1)
	writeTestFile(t, dir, interop.ManifestFileName, content)
	info, err := inspect.Model(dir, inspect.DefaultLimits())
	if err != nil {
		t.Fatalf("Model: %v", err)
	}
	if !hasProblem(info, inspect.ProblemManifestFixture) || info.Manifest.Verified {
		t.Fatalf("problem = %+v, verified = %v", info.Problems, info.Manifest.Verified)
	}
}

func TestModelInvalidInput(t *testing.T) {
	if _, err := inspect.Model("", inspect.DefaultLimits()); !errors.Is(err, errs.ErrInvalidArgument) {
		t.Fatalf("empty dir error = %v; want ErrInvalidArgument", err)
	}
	path := filepath.Join(t.TempDir(), "not-a-dir")
	writeTestFile(t, filepath.Dir(path), "not-a-dir", "x")
	if _, err := inspect.Model(path, inspect.DefaultLimits()); !errors.Is(err, errs.ErrInvalidArgument) {
		t.Fatalf("file dir error = %v; want ErrInvalidArgument", err)
	}
	limits := inspect.DefaultLimits()
	limits.HuggingFace.MaxFileBytes = 0
	if err := limits.Validate(); !errors.Is(err, errs.ErrInvalidArgument) {
		t.Fatalf("limits error = %v; want ErrInvalidArgument", err)
	}
}
