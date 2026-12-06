package interop

import (
	"errors"
	"path/filepath"
	"strings"
	"testing"

	"github.com/adhitiad/gotorch/src/dtype"
	"github.com/adhitiad/gotorch/src/errs"
)

func TestParseHuggingFaceConfigAndArchitectureMapping(t *testing.T) {
	config := parseHuggingFaceTestConfig(t, validHuggingFaceConfigJSON)
	if config.ModelType != "llama" || len(config.Architectures) != 1 || config.Architectures[0] != "LlamaForCausalLM" {
		t.Fatalf("unexpected identity: %+v", config)
	}
	if config.GoTorchDType != dtype.Float16 || config.TorchDType != "float16" {
		t.Fatalf("dtype = %s/%s, want float16/Float16", config.TorchDType, config.GoTorchDType)
	}
	if config.NumKeyValueHeads != 8 || config.NumAttentionHeads != 32 || config.RoPETheta != 10000 {
		t.Fatalf("unexpected transformer dims: %+v", config)
	}
	if config.Architecture.GoTorchArch != GoTorchArchTransformerDecoderBlock || config.Architecture.Status != StatusExperimental {
		t.Fatalf("unexpected architecture mapping: %+v", config.Architecture)
	}
	if config.Architecture.FeedForward != HuggingFaceFeedForwardSwiGLU || config.Architecture.Position != HuggingFacePositionRoPE {
		t.Fatalf("unexpected architecture options: %+v", config.Architecture)
	}

	clone := config.Clone()
	clone.Architectures[0] = "Mutated"
	clone.BOS[0] = 99
	clone.Architecture.HFClasses[0] = "Mutated"
	if config.Architectures[0] != "LlamaForCausalLM" || config.BOS[0] != 1 || config.Architecture.HFClasses[0] != "LlamaModel" {
		t.Fatal("Clone did not isolate config slices")
	}
	if (*HuggingFaceConfig)(nil).Clone() != nil {
		t.Fatal("nil config Clone should return nil")
	}
}

func TestParseHuggingFaceConfigRejectsUnsupportedInput(t *testing.T) {
	cases := []struct {
		name    string
		content string
		want    error
		limit   bool
	}{
		{"auto dtype", strings.Replace(validHuggingFaceConfigJSON, `"float16"`, `"auto"`, 1), errs.ErrUnsupportedDType, false},
		{"unknown dtype", strings.Replace(validHuggingFaceConfigJSON, `"float16"`, `"float8"`, 1), errs.ErrUnsupportedDType, false},
		{"unknown model type", strings.Replace(validHuggingFaceConfigJSON, `"llama"`, `"unknown-model"`, 1), errs.ErrUnsupportedOperation, false},
		{"planned model type", strings.NewReplacer(`"llama"`, `"bert"`, `"LlamaForCausalLM"`, `"BertModel"`, `"silu"`, `"gelu"`).Replace(validHuggingFaceConfigJSON), errs.ErrUnsupportedOperation, false},
		{"unknown class", strings.Replace(validHuggingFaceConfigJSON, `"LlamaForCausalLM"`, `"UnknownModel"`, 1), errs.ErrUnsupportedOperation, false},
		{"activation mismatch", strings.Replace(validHuggingFaceConfigJSON, `"silu"`, `"gelu"`, 1), errs.ErrUnsupportedOperation, false},
		{"unknown field", strings.Replace(validHuggingFaceConfigJSON, `"model_type": "llama",`, `"model_type": "llama", "secret": 1,`, 1), errs.ErrUnsupportedOperation, false},
		{"duplicate field", strings.Replace(validHuggingFaceConfigJSON, `"model_type": "llama",`, `"model_type": "llama", "model_type": "llama",`, 1), errs.ErrInvalidSerialization, false},
		{"trailing JSON", validHuggingFaceConfigJSON + ` {}`, errs.ErrInvalidSerialization, false},
		{"missing required", strings.Replace(validHuggingFaceConfigJSON, "  \"vocab_size\": 32000,\n", "", 1), errs.ErrInvalidSerialization, false},
		{"indivisible hidden size", strings.Replace(validHuggingFaceConfigJSON, `"hidden_size": 4096`, `"hidden_size": 4095`, 1), errs.ErrInvalidArgument, false},
		{"negative token id", strings.Replace(validHuggingFaceConfigJSON, `"bos_token_id": 1`, `"bos_token_id": -1`, 1), nil, true},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			_, err := ParseHuggingFaceConfig([]byte(tc.content), DefaultHuggingFaceLimits())
			if err == nil {
				t.Fatal("expected error")
			}
			if tc.limit {
				if !IsResourceLimit(err) {
					t.Fatalf("expected ResourceLimitError, got %v", err)
				}
				return
			}
			if !errors.Is(err, tc.want) {
				t.Fatalf("error = %v, want %v", err, tc.want)
			}
		})
	}
}

func TestHuggingFaceActivationVariants(t *testing.T) {
	for _, tc := range []struct {
		hiddenAct string
		want      HuggingFaceFeedForward
	}{
		{"gelu", HuggingFaceFeedForwardGELU},
		{"gelu_new", HuggingFaceFeedForwardGELUTanh},
		{"gelu_pytorch_tanh", HuggingFaceFeedForwardGELUTanh},
		{"silu", HuggingFaceFeedForwardSwiGLU},
		{"swiglu", HuggingFaceFeedForwardSwiGLU},
	} {
		got, err := huggingFaceActivation(tc.hiddenAct)
		if err != nil {
			t.Fatalf("hidden_act %q: %v", tc.hiddenAct, err)
		}
		if got != tc.want {
			t.Fatalf("hidden_act %q = %q, want %q", tc.hiddenAct, got, tc.want)
		}
	}
	for _, hiddenAct := range []string{"", "relu", "gelu_fast"} {
		if _, err := huggingFaceActivation(hiddenAct); !errors.Is(err, errs.ErrUnsupportedOperation) {
			t.Fatalf("hidden_act %q: error %v, want unsupported", hiddenAct, err)
		}
	}

	// GPT-2 memakai gelu_new; "gelu" (exact) tidak boleh diterima diam-diam.
	gpt2 := HuggingFaceArchitecture{
		ModelType: "gpt2", FeedForward: HuggingFaceFeedForwardGELUTanh,
		Norm: HuggingFaceNormLayer, Position: HuggingFacePositionLearned,
	}
	values := &huggingFaceConfigValues{heads: 2, hiddenSize: 4, hiddenAct: "gelu"}
	if err := validateHuggingFaceConfigShape(values, gpt2); err == nil {
		t.Fatal("exact gelu must not validate for a gelu_new architecture")
	}
	values.hiddenAct = "gelu_new"
	if err := validateHuggingFaceConfigShape(values, gpt2); err != nil {
		t.Fatalf("gelu_new for GPT-2: %v", err)
	}
}

func TestParseHuggingFaceConfigResourceLimits(t *testing.T) {
	cases := []struct {
		name    string
		limits  HuggingFaceLimits
		content string
	}{
		{"file bytes", func() HuggingFaceLimits { l := DefaultHuggingFaceLimits(); l.MaxFileBytes = 10; return l }(), validHuggingFaceConfigJSON},
		{"object fields", func() HuggingFaceLimits { l := DefaultHuggingFaceLimits(); l.MaxObjectFields = 2; return l }(), validHuggingFaceConfigJSON},
		{"string bytes", func() HuggingFaceLimits { l := DefaultHuggingFaceLimits(); l.MaxStringBytes = 4; return l }(), validHuggingFaceConfigJSON},
		{"generation length", func() HuggingFaceLimits { l := DefaultHuggingFaceLimits(); l.MaxGenerationLength = 10; return l }(), validHuggingFaceConfigJSON},
		{"token id", func() HuggingFaceLimits { l := DefaultHuggingFaceLimits(); l.MaxTokenID = 1; return l }(), validHuggingFaceConfigJSON},
		{"array items", func() HuggingFaceLimits { l := DefaultHuggingFaceLimits(); l.MaxArrayItems = 1; return l }(), strings.Replace(validHuggingFaceConfigJSON, `["LlamaForCausalLM"]`, `["LlamaForCausalLM", "LlamaModel"]`, 1)},
		{"depth", func() HuggingFaceLimits { l := DefaultHuggingFaceLimits(); l.MaxDepth = 1; return l }(), strings.Replace(validHuggingFaceConfigJSON, `["LlamaForCausalLM"]`, `[[["LlamaForCausalLM"]]]`, 1)},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			_, err := ParseHuggingFaceConfig([]byte(tc.content), tc.limits)
			if !IsResourceLimit(err) {
				t.Fatalf("expected ResourceLimitError, got %v", err)
			}
		})
	}
}

func TestReadHuggingFaceConfigFile(t *testing.T) {
	path := writeHuggingFaceTestFile(t, HuggingFaceConfigFileName, validHuggingFaceConfigJSON)
	config, err := ReadHuggingFaceConfigFile(path, DefaultHuggingFaceLimits())
	if err != nil {
		t.Fatalf("ReadHuggingFaceConfigFile: %v", err)
	}
	if config.ModelType != "llama" {
		t.Fatalf("model_type = %q, want llama", config.ModelType)
	}

	limits := DefaultHuggingFaceLimits()
	limits.MaxFileBytes = 10
	if _, err := ReadHuggingFaceConfigFile(path, limits); !IsResourceLimit(err) {
		t.Fatalf("expected ResourceLimitError, got %v", err)
	}
	missing := filepath.Join(t.TempDir(), "missing.json")
	if _, err := ReadHuggingFaceConfigFile(missing, DefaultHuggingFaceLimits()); err == nil {
		t.Fatal("missing file should fail")
	}
}
