package interop

import (
	"errors"
	"testing"

	"github.com/adhitiad/gotorch/src/dtype"
	"github.com/adhitiad/gotorch/src/errs"
)

func TestResolveHuggingFacePlan(t *testing.T) {
	config := parseHuggingFaceTestConfig(t, validHuggingFaceConfigJSON)
	metadata := parseHuggingFaceTestGeneration(t, validHuggingFaceGenerationJSON)
	plan, err := ResolveHuggingFacePlan(config, metadata)
	if err != nil {
		t.Fatalf("ResolveHuggingFacePlan: %v", err)
	}
	if plan.Architecture.GoTorchArch != GoTorchArchTransformerDecoderBlock || plan.DType != dtype.Float16 {
		t.Fatalf("unexpected mapping: %+v", plan)
	}
	if plan.VocabularySize != 32000 || plan.ModelDim != 4096 || plan.HiddenDim != 11008 || plan.HeadDim != 128 {
		t.Fatalf("unexpected dimensions: %+v", plan)
	}
	if plan.QueryHeads != 32 || plan.KeyValueHeads != 8 || plan.Layers != 32 || plan.MaxPositionEmbeddings != 4096 {
		t.Fatalf("unexpected heads/layers: %+v", plan)
	}
	if plan.SamplingConfig.Temperature != 0.8 || plan.SamplingConfig.TopK != 50 || plan.SamplingConfig.TopP != 0.9 {
		t.Fatalf("unexpected sampling config: %+v", plan.SamplingConfig)
	}
	if plan.SamplingConfig.RepetitionPenalty != 1.1 || !plan.DoSample || plan.NumReturnSequences != 1 {
		t.Fatalf("unexpected generation options: %+v", plan)
	}
	if plan.MaxLength != 2048 || plan.MaxNewTokens != 128 {
		t.Fatalf("unexpected generation lengths: %+v", plan)
	}
	if len(plan.EOS) != 2 || plan.EOS[0] != 2 || plan.EOS[1] != 3 {
		t.Fatalf("unexpected EOS override: %+v", plan.EOS)
	}

	stop := plan.StopCondition()
	if !stop(3, "", nil) {
		t.Fatal("EOS token should stop generation")
	}
	if !stop(999, "", make([]int64, 128)) {
		t.Fatal("max_new_tokens should stop generation")
	}
	if stop(999, "", make([]int64, 127)) {
		t.Fatal("below max_new_tokens should not stop")
	}

	clone := plan.Clone()
	clone.EOS[0] = 99
	clone.Architecture.HFClasses[0] = "Mutated"
	if plan.EOS[0] != 2 || plan.Architecture.HFClasses[0] != "LlamaModel" {
		t.Fatal("Clone did not isolate plan slices")
	}
	if (*HuggingFacePlan)(nil).Clone() != nil {
		t.Fatal("nil plan Clone should return nil")
	}
	if (*HuggingFacePlan)(nil).StopCondition()(1, "", nil) {
		t.Fatal("nil plan should have no stop condition")
	}
}

func TestResolveHuggingFacePlanWithoutGeneration(t *testing.T) {
	config := parseHuggingFaceTestConfig(t, validHuggingFaceConfigJSON)
	plan, err := ResolveHuggingFacePlan(config, nil)
	if err != nil {
		t.Fatalf("ResolveHuggingFacePlan: %v", err)
	}
	if plan.DoSample || plan.MaxNewTokens != 0 || plan.MaxLength != 0 || plan.NumReturnSequences != 1 {
		t.Fatalf("unexpected defaults: %+v", plan)
	}
	if plan.SamplingConfig.Temperature != 1 || plan.SamplingConfig.TopK != 0 || plan.SamplingConfig.RepetitionPenalty != 1 {
		t.Fatalf("unexpected sampling defaults: %+v", plan.SamplingConfig)
	}
	stop := plan.StopCondition()
	if !stop(2, "", nil) || stop(999, "", nil) {
		t.Fatal("config EOS should be the only stop condition")
	}
}

func TestResolveHuggingFacePlanRejectsBadInput(t *testing.T) {
	base := parseHuggingFaceTestConfig(t, validHuggingFaceConfigJSON)
	cases := []struct {
		name     string
		config   *HuggingFaceConfig
		metadata *HuggingFaceGenerationMetadata
		want     error
	}{
		{"nil config", nil, nil, errs.ErrInvalidArgument},
		{"mismatched dtype", func() *HuggingFaceConfig { c := base.Clone(); c.GoTorchDType = dtype.Float32; return c }(), nil, errs.ErrUnsupportedDType},
		{"bad divisibility", func() *HuggingFaceConfig { c := base.Clone(); c.HiddenSize = 4095; return c }(), nil, errs.ErrInvalidArgument},
		{"bad kv heads", func() *HuggingFaceConfig { c := base.Clone(); c.NumKeyValueHeads = 7; return c }(), nil, errs.ErrInvalidArgument},
		{"manual metadata sequences", nil, &HuggingFaceGenerationMetadata{HasNumReturnSequences: true, NumReturnSequences: 2}, errs.ErrUnsupportedOperation},
		{"manual metadata top_p", nil, &HuggingFaceGenerationMetadata{HasTopP: true, TopP: 2}, errs.ErrInvalidArgument},
		{"manual metadata token id", nil, &HuggingFaceGenerationMetadata{EOS: []int64{-1}}, errs.ErrInvalidArgument},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			config := tc.config
			if config == nil && tc.name != "nil config" {
				config = base.Clone()
			}
			_, err := ResolveHuggingFacePlan(config, tc.metadata)
			if !errors.Is(err, tc.want) {
				t.Fatalf("error = %v, want %v", err, tc.want)
			}
		})
	}
}

func TestHuggingFaceArchitectureRegistry(t *testing.T) {
	if err := ValidateMatrix(); err != nil {
		t.Fatalf("ValidateMatrix: %v", err)
	}
	summary := Summary()
	if summary.Version != CompatibilityMatrixVersion || summary.Architectures != len(HuggingFaceArchitectures()) {
		t.Fatalf("unexpected summary: %+v", summary)
	}
	if HuggingFaceMetadataVersion != 1 {
		t.Fatalf("HuggingFaceMetadataVersion = %d, want 1", HuggingFaceMetadataVersion)
	}
	entries := HuggingFaceArchitectures()
	if len(entries) == 0 {
		t.Fatal("architecture registry is empty")
	}
	entries[0].HFClasses[0] = "Mutated"
	if again := HuggingFaceArchitectures(); again[0].HFClasses[0] == "Mutated" {
		t.Fatal("HuggingFaceArchitectures did not return a copy")
	}
	if _, ok := LookupHuggingFaceArchitecture("llama"); !ok {
		t.Fatal("llama should be registered")
	}
	if _, ok := LookupHuggingFaceArchitecture("not-registered"); ok {
		t.Fatal("unknown model_type should not be registered")
	}
	if _, err := ValidateHuggingFaceArchitecture("bert", "BertModel", dtype.Float32); !errors.Is(err, errs.ErrUnsupportedOperation) {
		t.Fatalf("planned architecture error = %v, want ErrUnsupportedOperation", err)
	}
	if _, err := ValidateHuggingFaceArchitecture("llama", "LlamaModel", dtype.Int64); !errors.Is(err, errs.ErrUnsupportedDType) {
		t.Fatalf("dtype error = %v, want ErrUnsupportedDType", err)
	}
}
