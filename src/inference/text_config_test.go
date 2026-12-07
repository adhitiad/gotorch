package inference

import (
	"context"
	"testing"

	"github.com/adhitiad/gotorch/src/generation"
	"github.com/adhitiad/gotorch/src/interop"
	"github.com/adhitiad/gotorch/src/tensor"
)

func testPlan() *interop.HuggingFacePlan {
	return &interop.HuggingFacePlan{
		EOS:                   []int64{2, 3},
		DoSample:              true,
		MaxNewTokens:          7,
		MaxLength:             20,
		MaxPositionEmbeddings: 32,
		SamplingConfig: generation.SamplingConfig{
			Temperature:       0.8,
			TopK:              40,
			TopP:              0.9,
			RepetitionPenalty: 1.1,
			Seed:              99,
		},
	}
}

func TestApplyHuggingFacePlanSampled(t *testing.T) {
	gen := &TextGenerator{}
	plan := testPlan()
	if err := gen.ApplyHuggingFacePlan(plan); err != nil {
		t.Fatal(err)
	}
	if gen.Sampling.Temperature != 0.8 || gen.Sampling.TopK != 40 || gen.Sampling.TopP != 0.9 {
		t.Fatalf("sampling not mapped: %+v", gen.Sampling)
	}
	if len(gen.StopTokenIDs) != 2 || gen.StopTokenIDs[0] != 2 || gen.StopTokenIDs[1] != 3 {
		t.Fatalf("stop tokens = %v", gen.StopTokenIDs)
	}
	if gen.Limits.MaxNewTokens != 7 {
		t.Fatalf("MaxNewTokens = %d", gen.Limits.MaxNewTokens)
	}
	if gen.Limits.MaxTotalTokens != 20 {
		t.Fatalf("MaxTotalTokens = %d, want max_length 20", gen.Limits.MaxTotalTokens)
	}
	if gen.Limits.MaxPromptTokens != 20 {
		t.Fatalf("MaxPromptTokens = %d, want 20", gen.Limits.MaxPromptTokens)
	}
	// Plan tidak boleh dibagikan: perubahan slice EOS plan asal tidak boleh
	// mengubah generator.
	plan.EOS[0] = 99
	if gen.StopTokenIDs[0] != 2 {
		t.Fatalf("generator shares EOS slice with plan: %v", gen.StopTokenIDs)
	}
}

func TestApplyHuggingFacePlanGreedy(t *testing.T) {
	gen := &TextGenerator{}
	plan := testPlan()
	plan.DoSample = false
	if err := gen.ApplyHuggingFacePlan(plan); err != nil {
		t.Fatal(err)
	}
	if gen.Sampling.Temperature != 0 || gen.Sampling.TopK != 0 || gen.Sampling.TopP != 0 {
		t.Fatalf("DoSample=false must force greedy: %+v", gen.Sampling)
	}
	if gen.Sampling.RepetitionPenalty != 1.1 {
		t.Fatalf("repetition penalty lost: %+v", gen.Sampling)
	}
}

func TestApplyHuggingFacePlanValidation(t *testing.T) {
	gen := &TextGenerator{}
	if err := gen.ApplyHuggingFacePlan(nil); err == nil {
		t.Fatal("nil plan must be rejected")
	}
	var nilGen *TextGenerator
	if err := nilGen.ApplyHuggingFacePlan(testPlan()); err == nil {
		t.Fatal("nil generator must be rejected")
	}
	bad := testPlan()
	bad.SamplingConfig.Temperature = -1
	if err := gen.ApplyHuggingFacePlan(bad); err == nil {
		t.Fatal("invalid sampling must be rejected")
	}
}

func TestTextGeneratorCachePolicyPassThrough(t *testing.T) {
	gen := &TextGenerator{
		ForwardFn: func(_ context.Context, inputIDs []int64, cache *generation.KVCache) (*tensor.Tensor, *generation.KVCache, error) {
			return nil, nil, nil
		},
		Sampling:    generation.SamplingConfig{Temperature: 0, RepetitionPenalty: 1},
		Limits:      TextLimits{MaxPromptTokens: 8, MaxNewTokens: 4, MaxTotalTokens: 12},
		CachePolicy: generation.CachePolicy{Capacity: 2, Eviction: generation.CacheEvictionReject},
	}
	_, err := gen.Generate(context.Background(), TextRequest{PromptIDs: []int64{1, 2, 3}})
	if err == nil {
		t.Fatal("prompt larger than cache capacity must fail")
	}
}
