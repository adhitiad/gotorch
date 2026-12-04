package generation

import (
	"context"
	"errors"
	"testing"

	"github.com/adhitiad/gotorch/src/errs"
	"github.com/adhitiad/gotorch/src/tensor"
)

// TestGenerationErrorPathSamplingConfig memastikan SamplingConfig.Validate
// menolak konfigurasi sampling yang tidak valid dengan error eksplisit.
func TestGenerationErrorPathSamplingConfig(t *testing.T) {
	// Temperatur negatif.
	if err := (SamplingConfig{Temperature: -0.5}).Validate(); !errors.Is(err, errs.ErrInvalidArgument) {
		t.Fatalf("temperature negatif: %v", err)
	}
	// TopP di luar [0,1].
	if err := (SamplingConfig{TopP: -0.1}).Validate(); !errors.Is(err, errs.ErrInvalidArgument) {
		t.Fatalf("topP negatif: %v", err)
	}
	if err := (SamplingConfig{TopP: 1.1}).Validate(); !errors.Is(err, errs.ErrInvalidArgument) {
		t.Fatalf("topP > 1: %v", err)
	}
	// RepetitionPenalty nol atau negatif.
	if err := (SamplingConfig{RepetitionPenalty: 0}).Validate(); !errors.Is(err, errs.ErrInvalidArgument) {
		t.Fatalf("repetitionPenalty=0: %v", err)
	}
	if err := (SamplingConfig{RepetitionPenalty: -1}).Validate(); !errors.Is(err, errs.ErrInvalidArgument) {
		t.Fatalf("repetitionPenalty<0: %v", err)
	}
	// Konfigurasi valid.
	for _, cfg := range []SamplingConfig{
		DefaultSamplingConfig(),
		{Temperature: 0, TopK: 0, TopP: 0, RepetitionPenalty: 1.0},
		{Temperature: 2.0, TopK: 5, TopP: 0.9, RepetitionPenalty: 1.2},
	} {
		if err := cfg.Validate(); err != nil {
			t.Fatalf("config valid %+v: %v", cfg, err)
		}
	}
}

// forwardError adalah mock forward yang selalu gagal.
func forwardError(ctx context.Context, inputIDs []int64, cache *KVCache) (*tensor.Tensor, *KVCache, error) {
	return nil, nil, errors.New("forward failed")
}

// TestGenerationErrorPathGenerate memastikan Generate menolak input tidak valid
// dan error forward dengan error eksplisit.
func TestGenerationErrorPathGenerate(t *testing.T) {
	stop := StopOnMaxTokens(5)

	// Generator nil.
	if _, err := (*Generator)(nil).Generate(context.Background(), []int64{1}, stop); !errors.Is(err, errs.ErrInvalidArgument) {
		t.Fatal("nil generator: expected error")
	}
	// ForwardFn nil.
	g := &Generator{Config: DefaultSamplingConfig()}
	if _, err := g.Generate(context.Background(), []int64{1}, stop); !errors.Is(err, errs.ErrInvalidArgument) {
		t.Fatalf("nil ForwardFn: %v", err)
	}
	// Konteks dibatalkan.
	valid := &Generator{ForwardFn: mockForward, Config: DefaultSamplingConfig()}
	valid.Config.Temperature = 0 // greedy
	ctx, cancel := context.WithCancel(context.Background())
	cancel()
	if _, err := valid.Generate(ctx, []int64{1}, stop); err == nil {
		t.Fatal("canceled ctx: expected error")
	}
	// Forward gagal -> ErrInvalidState.
	bad := &Generator{ForwardFn: forwardError, Config: DefaultSamplingConfig()}
	if _, err := bad.Generate(context.Background(), []int64{1}, stop); !errors.Is(err, errs.ErrInvalidState) {
		t.Fatalf("forward error: %v", err)
	}
}

// TestGenerationErrorPathKVCache memastikan operasi KVCache menolak layer
// yang tidak valid dan menangani cache nil dengan aman.
func TestGenerationErrorPathKVCache(t *testing.T) {
	cache := NewKVCache(2)
	// Get layer di luar jangkauan.
	if cache.Get(-1) != nil {
		t.Fatal("Get(-1): expected nil")
	}
	if cache.Get(2) != nil {
		t.Fatal("Get(2): expected nil")
	}
	// Set layer di luar jangkauan tidak panic.
	cache.Set(-1, nil, nil)
	cache.Set(2, nil, nil)
	// Cache nil aman.
	var nilCache *KVCache
	if nilCache.Len() != 0 {
		t.Fatal("nil cache Len: expected 0")
	}
	if nilCache.Get(0) != nil {
		t.Fatal("nil cache Get: expected nil")
	}
	nilCache.Set(0, nil, nil)
	if err := nilCache.Close(); err != nil {
		t.Fatalf("nil cache Close: %v", err)
	}
	_ = cache
}

// TestGenerationErrorPathStopCondition memastikan stop condition berperilaku
// sebagaimana diharapkan.
func TestGenerationErrorPathStopCondition(t *testing.T) {
	// StopOnMaxTokens berhenti setelah N token.
	stop5 := StopOnMaxTokens(5)
	if stop5(0, "", []int64{1, 2, 3, 4}) {
		t.Fatal("StopOnMaxTokens(4): should not stop")
	}
	if !stop5(0, "", []int64{1, 2, 3, 4, 5}) {
		t.Fatal("StopOnMaxTokens(5): should stop")
	}
	// StopOnToken berhenti pada token tertentu.
	stopTok := StopOnToken(7, 9)
	if stopTok(5, "", nil) {
		t.Fatal("StopOnToken(5): should not stop")
	}
	if !stopTok(7, "", nil) {
		t.Fatal("StopOnToken(7): should stop")
	}
	// CompositeStopCondition (OR).
	comp := CompositeStopCondition(stop5, stopTok)
	if comp(5, "", []int64{1, 2, 3, 4}) {
		t.Fatal("Composite(4 tokens, id 5): should not stop")
	}
	if !comp(7, "", []int64{1}) {
		t.Fatal("Composite(id 7): should stop")
	}
	if !comp(0, "", []int64{1, 2, 3, 4, 5}) {
		t.Fatal("Composite(5 tokens): should stop")
	}
}
