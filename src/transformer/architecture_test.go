package transformer

import (
	"math"
	"testing"

	"github.com/adhitiad/gotorch/src/dtype"
	"github.com/adhitiad/gotorch/src/nn"
)

func mustLookupArchitecture(t *testing.T, id string) ArchitectureDescriptor {
	t.Helper()
	desc, ok := LookupArchitecture(id, 0)
	if !ok {
		t.Fatalf("architecture %q not registered", id)
	}
	return desc
}

func TestBuiltinArchitecturesRegistered(t *testing.T) {
	seen := map[string]bool{}
	for _, desc := range BuiltinArchitectures() {
		if desc.Version != ArchitectureVersion {
			t.Fatalf("builtin %q version %d, want %d", desc.ID, desc.Version, ArchitectureVersion)
		}
		if err := desc.Validate(); err != nil {
			t.Fatalf("builtin %q invalid: %v", desc.ID, err)
		}
		seen[desc.ID] = true
	}
	for _, id := range []string{"decoder-only", "encoder", "encoder-decoder"} {
		if !seen[id] {
			t.Fatalf("missing builtin architecture %q", id)
		}
	}
	if _, ok := LookupArchitecture("does-not-exist", 0); ok {
		t.Fatal("unknown architecture lookup must miss")
	}
}

func TestRegisterArchitecture(t *testing.T) {
	desc := ArchitectureDescriptor{
		ID: "test-custom", Version: 1, Kind: ArchitectureKindDecoderOnly,
		Norm: ComponentNormRMS, FeedForward: ComponentFFNGELU, Position: ComponentPositionNone,
		LMHead: true, Description: "test fixture",
	}
	if err := RegisterArchitecture(desc); err != nil {
		t.Fatalf("RegisterArchitecture: %v", err)
	}
	if err := RegisterArchitecture(desc); err == nil {
		t.Fatal("duplicate architecture registration must fail")
	}
	got, ok := LookupArchitecture("test-custom", 1)
	if !ok || got.Kind != ArchitectureKindDecoderOnly {
		t.Fatalf("lookup custom: %+v ok=%v", got, ok)
	}
	bad := desc
	bad.ID = "test-bad"
	bad.Norm = "bogus"
	if err := RegisterArchitecture(bad); err == nil {
		t.Fatal("descriptor with unknown norm must be rejected")
	}
}

func validModelConfig() ModelConfig {
	return ModelConfig{
		VocabularySize: 11,
		HiddenDim:      8,
		Layers:         2,
		QueryHeads:     4,
		MaxSeqLen:      16,
		DType:          dtype.Float32,
		RNG:            nn.NewRNG(7),
	}
}

func TestModelConfigValidation(t *testing.T) {
	if err := validModelConfig().Validate(); err != nil {
		t.Fatalf("valid config rejected: %v", err)
	}
	cases := map[string]func(*ModelConfig){
		"zero vocab":       func(c *ModelConfig) { c.VocabularySize = 0 },
		"zero layers":      func(c *ModelConfig) { c.Layers = 0 },
		"kv not dividing":  func(c *ModelConfig) { c.KeyValueHeads = 3 },
		"kv exceeds query": func(c *ModelConfig) { c.KeyValueHeads = 8 },
		"head dim mismatch": func(c *ModelConfig) {
			c.HeadDim = 3
		},
		"hidden not divisible": func(c *ModelConfig) { c.QueryHeads = 3 },
		"unsupported dtype":    func(c *ModelConfig) { c.DType = dtype.Float16 },
		"rope without context": func(c *ModelConfig) { c.Position = ComponentPositionRoPE; c.MaxSeqLen = 0 },
		"rope odd head dim": func(c *ModelConfig) {
			c.Position = ComponentPositionRoPE
			c.HeadDim = 3
			c.QueryHeads = 2
			c.HiddenDim = 6
		},
		"unknown norm":       func(c *ModelConfig) { c.Norm = "bogus" },
		"unknown position":   func(c *ModelConfig) { c.Position = "alibi" },
		"dimension overflow": func(c *ModelConfig) { c.VocabularySize = math.MaxInt64 / 2 },
	}
	for name, mutate := range cases {
		cfg := validModelConfig()
		mutate(&cfg)
		if err := cfg.Validate(); err == nil {
			t.Errorf("%s: config must be rejected", name)
		}
	}
}

func TestResolveModelConfigDefaultsAndConflicts(t *testing.T) {
	desc := mustLookupArchitecture(t, "decoder-only")
	cfg := validModelConfig()
	cfg.QueryHeads = 2
	resolved, err := resolveModelConfig(desc, cfg)
	if err != nil {
		t.Fatalf("resolve: %v", err)
	}
	if resolved.Norm != ComponentNormRMS || resolved.FeedForward != ComponentFFNSwiGLU || resolved.Position != ComponentPositionRoPE {
		t.Fatalf("descriptor defaults not applied: %+v", resolved.ModelConfig)
	}
	if resolved.KVHeads != 2 || resolved.ResolvedHeadDim != 4 || resolved.Intermediate != 32 {
		t.Fatalf("derived dims wrong: kv=%d head=%d inter=%d", resolved.KVHeads, resolved.ResolvedHeadDim, resolved.Intermediate)
	}
	if !resolved.HasLMHead || resolved.Tie {
		t.Fatalf("head defaults wrong: head=%v tie=%v", resolved.HasLMHead, resolved.Tie)
	}
	if _, err := resolved.ParameterCount(); err != nil {
		t.Fatalf("ParameterCount: %v", err)
	}

	conflict := validModelConfig()
	conflict.Norm = ComponentNormLayer
	if _, err := resolveModelConfig(desc, conflict); err == nil {
		t.Fatal("config norm conflicting with descriptor must be rejected")
	}
}

func TestModelKindMismatchRejected(t *testing.T) {
	encDesc := mustLookupArchitecture(t, "encoder")
	cfg := validModelConfig()
	if _, err := NewDecoderOnlyModel("bad", encDesc, cfg); err == nil {
		t.Fatal("decoder-only constructor must reject encoder descriptor")
	}
	decDesc := mustLookupArchitecture(t, "decoder-only")
	if _, err := NewEncoderModel("bad", decDesc, cfg); err == nil {
		t.Fatal("encoder constructor must reject decoder-only descriptor")
	}
	if _, err := NewEncoderDecoderModel("bad", decDesc, cfg); err == nil {
		t.Fatal("encoder-decoder constructor must reject decoder-only descriptor")
	}
}
