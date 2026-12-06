package registry_test

import (
	"crypto/sha256"
	"encoding/hex"
	"errors"
	"os"
	"path/filepath"
	"testing"

	"github.com/adhitiad/gotorch/src/errs"
	"github.com/adhitiad/gotorch/src/inspect"
	"github.com/adhitiad/gotorch/src/interop"
	"github.com/adhitiad/gotorch/src/registry"
)

const verifyConfigJSON = `{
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

const verifyManifestJSON = `{
  "manifest_version": 2,
  "matrix_version": 2,
  "architecture": "llama",
  "status": "experimental",
  "config": {"format": "huggingface", "version": 1},
  "tokenizer": {"format": "huggingface", "assets": ["vocab.json"]},
  "weights": {"format": "safetensors", "layout": "sharded", "index_version": 1},
  "dtypes": [
    {"format": "onnx", "name": "FLOAT"},
    {"format": "safetensors", "name": "F16"}
  ],
  "operations": [{"name": "Add", "opset": 13}],
  "parity": {"config": false, "tokenizer": false, "weights": false, "dtype": false, "inference": false},
  "fixtures": []
}`

const verifyIndexJSON = `{"metadata": {"total_size": 16}, "weight_map": {"layer.0.weight": "model.safetensors"}}`

func writeModelFixture(t *testing.T, dir string) string {
	t.Helper()
	files := map[string]string{
		interop.HuggingFaceConfigFileName: verifyConfigJSON,
		interop.ManifestFileName:          verifyManifestJSON,
		interop.SafetensorsIndexFileName:  verifyIndexJSON,
	}
	for name, content := range files {
		if err := os.WriteFile(filepath.Join(dir, name), []byte(content), 0o600); err != nil {
			t.Fatalf("write %s: %v", name, err)
		}
	}
	sum := sha256.Sum256([]byte(verifyConfigJSON))
	return hex.EncodeToString(sum[:])
}

func writeRegistryFixture(t *testing.T, dir, name, digestValue string) string {
	t.Helper()
	content := `{"schema_version":1,"entries":[{"name":"llama-local","version":"1.0.0",` +
		`"directory":"model","description":"Local model","artifacts":[` +
		`{"path":"config.json","digest":"` + digestValue + `"}]}]}`
	path := filepath.Join(dir, name)
	if err := os.WriteFile(path, []byte(content), 0o600); err != nil {
		t.Fatalf("write registry: %v", err)
	}
	return path
}

func TestVerify(t *testing.T) {
	root := t.TempDir()
	modelDir := filepath.Join(root, "model")
	if err := os.Mkdir(modelDir, 0o700); err != nil {
		t.Fatal(err)
	}
	configDigest := writeModelFixture(t, modelDir)
	path := writeRegistryFixture(t, root, registry.DefaultFileName, configDigest)
	reg, err := registry.ReadFile(path, registry.DefaultLimits())
	if err != nil {
		t.Fatal(err)
	}

	report, err := registry.Verify(reg, "llama-local", path, registry.DefaultLimits())
	if err != nil {
		t.Fatalf("Verify: %v", err)
	}
	if !report.OK || len(report.Problems) != 0 || len(report.Artifact) != 1 || !report.Artifact[0].Verified {
		t.Fatalf("report = %+v", report)
	}

	if err := os.WriteFile(filepath.Join(modelDir, interop.HuggingFaceConfigFileName),
		[]byte(verifyConfigJSON+"\n"), 0o600); err != nil {
		t.Fatal(err)
	}
	report, err = registry.Verify(reg, "llama-local", path, registry.DefaultLimits())
	if err != nil {
		t.Fatalf("Verify after corruption: %v", err)
	}
	if report.OK || len(report.Artifact) != 1 || report.Artifact[0].Verified {
		t.Fatalf("corrupt report = %+v", report)
	}
	found := false
	for _, problem := range report.Problems {
		if problem.Code == registry.ProblemArtifactDigestMismatch {
			found = true
		}
	}
	if !found {
		t.Fatalf("digest mismatch problem missing: %+v", report.Problems)
	}
}

func TestVerifyMissingArtifact(t *testing.T) {
	root := t.TempDir()
	modelDir := filepath.Join(root, "model")
	if err := os.Mkdir(modelDir, 0o700); err != nil {
		t.Fatal(err)
	}
	configDigest := writeModelFixture(t, modelDir)
	path := writeRegistryFixture(t, root, registry.DefaultFileName, configDigest)
	reg, err := registry.ReadFile(path, registry.DefaultLimits())
	if err != nil {
		t.Fatal(err)
	}
	if err := os.Remove(filepath.Join(modelDir, interop.HuggingFaceConfigFileName)); err != nil {
		t.Fatal(err)
	}
	report, err := registry.Verify(reg, "llama-local", path, registry.DefaultLimits())
	if err != nil {
		t.Fatalf("Verify: %v", err)
	}
	if report.OK || report.Artifact[0].Message != "artifact is missing" {
		t.Fatalf("report = %+v", report)
	}
	found := false
	for _, problem := range report.Problems {
		if problem.Code == inspect.ProblemMissingConfig || problem.Code == registry.ProblemArtifactMissing {
			found = true
		}
	}
	if !found {
		t.Fatalf("missing artifact problem absent: %+v", report.Problems)
	}
}

func TestVerifyAllAndUnknown(t *testing.T) {
	root := t.TempDir()
	modelDir := filepath.Join(root, "model")
	if err := os.Mkdir(modelDir, 0o700); err != nil {
		t.Fatal(err)
	}
	configDigest := writeModelFixture(t, modelDir)
	path := writeRegistryFixture(t, root, registry.DefaultFileName, configDigest)
	reg, err := registry.ReadFile(path, registry.DefaultLimits())
	if err != nil {
		t.Fatal(err)
	}
	reports, err := registry.VerifyAll(reg, path, registry.DefaultLimits())
	if err != nil || len(reports) != 1 || !reports[0].OK {
		t.Fatalf("VerifyAll = %+v, %v", reports, err)
	}
	if _, err := registry.Verify(reg, "missing", path, registry.DefaultLimits()); !errors.Is(err, errs.ErrUnsupportedOperation) {
		t.Fatalf("unknown model error = %v; want ErrUnsupportedOperation", err)
	}
}
