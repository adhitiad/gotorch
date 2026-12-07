package main

import (
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/adhitiad/gotorch/src/cli"
	"github.com/adhitiad/gotorch/src/interop"
)

const cliModelConfig = `{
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

const cliModelManifest = `{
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

const cliModelIndex = `{"metadata": {"total_size": 16}, "weight_map": {"layer.0.weight": "model.safetensors"}}`

func writeCLIModel(t *testing.T) string {
	t.Helper()
	dir := filepath.Join(t.TempDir(), "model")
	if err := os.Mkdir(dir, 0o700); err != nil {
		t.Fatal(err)
	}
	for name, content := range map[string]string{
		interop.HuggingFaceConfigFileName: cliModelConfig,
		interop.ManifestFileName:          cliModelManifest,
		interop.SafetensorsIndexFileName:  cliModelIndex,
	} {
		if err := os.WriteFile(filepath.Join(dir, name), []byte(content), 0o600); err != nil {
			t.Fatalf("write %s: %v", name, err)
		}
	}
	return dir
}

func writeCLIRegistry(t *testing.T, dir string) string {
	t.Helper()
	sum := sha256.Sum256([]byte(cliModelConfig))
	content := `{"schema_version":1,"entries":[{"name":"llama-local","version":"1.0.0",` +
		`"directory":"model","description":"Local model","artifacts":[` +
		`{"path":"config.json","digest":"` + hex.EncodeToString(sum[:]) + `"}]}]}`
	path := filepath.Join(dir, "models.json")
	if err := os.WriteFile(path, []byte(content), 0o600); err != nil {
		t.Fatal(err)
	}
	return path
}

func TestRunEnvironmentCommand(t *testing.T) {
	code, stdout, stderr := execute("--format=json", "env")
	if code != cli.ExitOK || stderr != "" {
		t.Fatalf("run = %d, stdout %q, stderr %q", code, stdout, stderr)
	}
	result := decodeEnvelope(t, stdout)
	if result.Command != "env" || result.Status != "ok" || len(result.Data) == 0 {
		t.Fatalf("envelope = %+v", result)
	}
	var data struct {
		GoVersion string `json:"go_version"`
		Support   string `json:"support"`
	}
	if err := json.Unmarshal(result.Data, &data); err != nil {
		t.Fatal(err)
	}
	if data.GoVersion == "" || data.Support == "" {
		t.Fatalf("env data = %+v", data)
	}
}

func TestRunModelCommand(t *testing.T) {
	dir := writeCLIModel(t)
	code, stdout, stderr := execute("--format=json", "model", "--dir="+dir)
	if code != cli.ExitOK || stderr != "" {
		t.Fatalf("run = %d, stdout %q, stderr %q", code, stdout, stderr)
	}
	result := decodeEnvelope(t, stdout)
	if result.Command != "model" || result.Status != "ok" {
		t.Fatalf("envelope = %+v", result)
	}
	if !strings.Contains(string(result.Data), `"model_type":"llama"`) {
		t.Fatalf("model data = %s", result.Data)
	}
	code, stdout, stderr = execute("--format=json", "model")
	if code != cli.ExitUsage || stderr != "" || !strings.Contains(stdout, "--dir is required") {
		t.Fatalf("run = %d, stdout %q, stderr %q", code, stdout, stderr)
	}
}

func TestRunRegistryCommands(t *testing.T) {
	root := filepath.Dir(writeCLIModel(t))
	path := writeCLIRegistry(t, root)

	code, stdout, stderr := execute("--format=json", "registry", "list", "--file="+path)
	if code != cli.ExitOK || stderr != "" {
		t.Fatalf("list = %d, stdout %q, stderr %q", code, stdout, stderr)
	}
	result := decodeEnvelope(t, stdout)
	if result.Command != "registry" || !strings.Contains(string(result.Data), `"name":"llama-local"`) {
		t.Fatalf("list envelope = %+v", result)
	}

	code, stdout, stderr = execute("--format=json", "registry", "verify", "--file="+path)
	if code != cli.ExitOK || stderr != "" {
		t.Fatalf("verify = %d, stdout %q, stderr %q", code, stdout, stderr)
	}
	result = decodeEnvelope(t, stdout)
	if !strings.Contains(string(result.Data), `"ok":true`) {
		t.Fatalf("verify data = %s", result.Data)
	}

	if err := os.WriteFile(filepath.Join(root, "model", interop.HuggingFaceConfigFileName),
		[]byte(cliModelConfig+"\n"), 0o600); err != nil {
		t.Fatal(err)
	}
	code, stdout, stderr = execute("--format=json", "registry", "verify", "--file="+path)
	if code != cli.ExitOK || stderr != "" {
		t.Fatalf("verify corrupt = %d, stdout %q, stderr %q", code, stdout, stderr)
	}
	result = decodeEnvelope(t, stdout)
	if !strings.Contains(string(result.Data), `"ok":false`) {
		t.Fatalf("verify corrupt data = %s", result.Data)
	}

	code, stdout, stderr = execute("--format=json", "registry", "unknown")
	if code != cli.ExitUsage || stderr != "" || !strings.Contains(stdout, "unknown registry subcommand") {
		t.Fatalf("unknown = %d, stdout %q, stderr %q", code, stdout, stderr)
	}
}

func TestRunValidateCommandModelDir(t *testing.T) {
	dir := writeCLIModel(t)
	code, stdout, stderr := execute("--format=json", "validate", "--dir="+dir)
	if code != cli.ExitOK || stderr != "" {
		t.Fatalf("run = %d, stdout %q, stderr %q", code, stdout, stderr)
	}
	result := decodeEnvelope(t, stdout)
	if result.Command != "validate" || result.Status != "ok" {
		t.Fatalf("envelope = %+v", result)
	}
	if !strings.Contains(string(result.Data), `"model_type":"llama"`) {
		t.Fatalf("validate data = %s", result.Data)
	}
}
