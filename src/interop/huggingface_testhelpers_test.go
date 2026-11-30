package interop

import (
	"os"
	"path/filepath"
	"testing"
)

const validHuggingFaceConfigJSON = `{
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

const validHuggingFaceGenerationJSON = `{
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

func writeHuggingFaceTestFile(t *testing.T, name, content string) string {
	t.Helper()
	path := filepath.Join(t.TempDir(), name)
	if err := os.WriteFile(path, []byte(content), 0o600); err != nil {
		t.Fatalf("write %s: %v", name, err)
	}
	return path
}

func parseHuggingFaceTestConfig(t *testing.T, content string) *HuggingFaceConfig {
	t.Helper()
	config, err := ParseHuggingFaceConfig([]byte(content), DefaultHuggingFaceLimits())
	if err != nil {
		t.Fatalf("ParseHuggingFaceConfig: %v", err)
	}
	return config
}

func parseHuggingFaceTestGeneration(t *testing.T, content string) *HuggingFaceGenerationMetadata {
	t.Helper()
	metadata, err := ParseHuggingFaceGeneration([]byte(content), DefaultHuggingFaceLimits())
	if err != nil {
		t.Fatalf("ParseHuggingFaceGeneration: %v", err)
	}
	return metadata
}
