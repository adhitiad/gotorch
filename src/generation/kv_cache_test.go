package generation

import (
	"context"
	"errors"
	"testing"

	"github.com/adhitiad/gotorch/src/dtype"
	"github.com/adhitiad/gotorch/src/errs"
	"github.com/adhitiad/gotorch/src/tensor"
)

// mockForward adalah fungsi forward sederhana untuk pengujian.
func mockForward(ctx context.Context, inputIDs []int64, cache *KVCache) (*tensor.Tensor, *KVCache, error) {
	if err := ctx.Err(); err != nil {
		return nil, nil, err
	}
	if len(inputIDs) == 0 {
		return nil, nil, errors.New("empty input")
	}
	// Buat logits dummy: token terakhir + 1 memiliki logit tertinggi
	lastID := inputIDs[len(inputIDs)-1]
	vocabSize := int64(10)
	values := make([]float32, vocabSize)
	for i := int64(0); i < vocabSize; i++ {
		if i == (lastID+1)%vocabSize {
			values[i] = 10.0 // logit tertinggi
		} else {
			values[i] = -10.0
		}
	}
	logits, err := tensor.NewTensor(dtype.Float32, int64(1), int64(1), vocabSize)
	if err != nil {
		return nil, nil, err
	}
	if err := tensor.Write(logits, values); err != nil {
		_ = logits.Close()
		return nil, nil, err
	}
	// Simpan inputIDs di cache untuk verifikasi
	if cache.Len() == 0 {
		cache = NewKVCache(1)
		cache.Set(0, tensorFromInt64(inputIDs), tensorFromInt64(inputIDs))
	}
	return logits, cache, nil
}

// tensorFromInt64 membuat tensor dari []int64.
func tensorFromInt64(values []int64) *tensor.Tensor {
	t, _ := tensor.NewTensor(dtype.Int64, int64(len(values)))
	_ = t
	return t
}

// TestGeneratorBasic menguji generation dasar dengan greedy decoding.
func TestGeneratorBasic(t *testing.T) {
	config := DefaultSamplingConfig()
	config.Temperature = 0 // greedy
	config.Seed = 42

	gen := NewGenerator(mockForward, config)
	ctx := context.Background()

	results, err := gen.Generate(ctx, []int64{1, 2, 3}, StopOnMaxTokens(3))
	if err != nil {
		t.Fatalf("Generate: %v", err)
	}
	if len(results) != 3 {
		t.Fatalf("expected 3 results, got %d", len(results))
	}
	// Setiap token harusnya adalah (prev + 1) % 10
	for i, r := range results {
		expected := (int64(i) + 4) % 10 // dimulai dari 3+1=4
		if r.TokenID != expected {
			t.Fatalf("result[%d].TokenID = %d, want %d", i, r.TokenID, expected)
		}
	}
}

// TestGeneratorStopOnToken menguji stop condition berdasarkan token.
func TestGeneratorStopOnToken(t *testing.T) {
	config := DefaultSamplingConfig()
	config.Temperature = 0 // greedy

	gen := NewGenerator(mockForward, config)
	ctx := context.Background()

	results, err := gen.Generate(ctx, []int64{1, 2, 3}, StopOnToken(7))
	if err != nil {
		t.Fatalf("Generate: %v", err)
	}
	// Harus berhenti ketika menghasilkan token 7
	found := false
	for _, r := range results {
		if r.TokenID == 7 {
			found = true
			break
		}
	}
	if !found {
		t.Fatal("expected token 7 to appear in results")
	}
}

// TestGeneratorStopOnMaxTokens menguji stop condition berdasarkan jumlah token.
func TestGeneratorStopOnMaxTokens(t *testing.T) {
	config := DefaultSamplingConfig()
	config.Temperature = 0 // greedy

	gen := NewGenerator(mockForward, config)
	ctx := context.Background()

	results, err := gen.Generate(ctx, []int64{1, 2, 3}, StopOnMaxTokens(5))
	if err != nil {
		t.Fatalf("Generate: %v", err)
	}
	if len(results) != 5 {
		t.Fatalf("expected 5 results, got %d", len(results))
	}
}

// TestGeneratorContextCancellation menguji pembatalan konteks.
func TestGeneratorContextCancellation(t *testing.T) {
	config := DefaultSamplingConfig()
	config.Temperature = 0

	gen := NewGenerator(mockForward, config)
	ctx, cancel := context.WithCancel(context.Background())
	cancel()

	_, err := gen.Generate(ctx, []int64{1, 2, 3}, StopOnMaxTokens(10))
	if err == nil {
		t.Fatal("expected context cancellation error")
	}
	if !errors.Is(err, context.Canceled) {
		t.Fatalf("expected context.Canceled, got %v", err)
	}
}

// TestGeneratorNilForwardFn menguji generator dengan forward function nil.
func TestGeneratorNilForwardFn(t *testing.T) {
	gen := NewGenerator(nil, DefaultSamplingConfig())
	ctx := context.Background()

	_, err := gen.Generate(ctx, []int64{1}, StopOnMaxTokens(1))
	if err == nil {
		t.Fatal("expected error for nil forward function")
	}
	if !errors.Is(err, errs.ErrInvalidArgument) {
		t.Fatalf("expected ErrInvalidArgument, got %v", err)
	}
}

// TestSamplingConfigValidate menguji validasi konfigurasi sampling.
func TestSamplingConfigValidate(t *testing.T) {
	// Valid
	if err := DefaultSamplingConfig().Validate(); err != nil {
		t.Fatalf("valid config rejected: %v", err)
	}

	// Temperature negatif
	cfg := DefaultSamplingConfig()
	cfg.Temperature = -1
	if err := cfg.Validate(); err == nil {
		t.Fatal("negative temperature should be rejected")
	}

	// TopP di luar rentang
	cfg = DefaultSamplingConfig()
	cfg.TopP = 1.5
	if err := cfg.Validate(); err == nil {
		t.Fatal("topP > 1 should be rejected")
	}

	// RepetitionPenalty <= 0
	cfg = DefaultSamplingConfig()
	cfg.RepetitionPenalty = 0
	if err := cfg.Validate(); err == nil {
		t.Fatal("repetitionPenalty <= 0 should be rejected")
	}
}

// TestStopOnToken menguji stop condition berdasarkan token.
func TestStopOnToken(t *testing.T) {
	stop := StopOnToken(1, 2, 3)
	if !stop(1, "", nil) {
		t.Fatal("StopOnToken(1) should return true for token 1")
	}
	if !stop(2, "", nil) {
		t.Fatal("StopOnToken(2) should return true for token 2")
	}
	if stop(4, "", nil) {
		t.Fatal("StopOnToken(4) should return false for token 4")
	}
}

// TestStopOnMaxTokens menguji stop condition berdasarkan jumlah token.
func TestStopOnMaxTokens(t *testing.T) {
	stop := StopOnMaxTokens(3)
	if stop(1, "", []int64{1, 2}) {
		t.Fatal("StopOnMaxTokens(3) should return false for 2 tokens")
	}
	if !stop(1, "", []int64{1, 2, 3}) {
		t.Fatal("StopOnMaxTokens(3) should return true for 3 tokens")
	}
}

// TestCompositeStopCondition menguji komposisi stop condition.
func TestCompositeStopCondition(t *testing.T) {
	stop := CompositeStopCondition(
		StopOnToken(5),
		StopOnMaxTokens(2),
	)
	if !stop(5, "", []int64{}) {
		t.Fatal("CompositeStopCondition should return true for token 5")
	}
	if !stop(1, "", []int64{1, 2}) {
		t.Fatal("CompositeStopCondition should return true for 2 tokens")
	}
	if stop(3, "", []int64{}) {
		t.Fatal("CompositeStopCondition should return false for token 3 with 0 tokens")
	}
}

// TestKVCache menguji operasi dasar KV cache.
func TestKVCache(t *testing.T) {
	cache := NewKVCache(2)
	if cache.Len() != 0 {
		t.Fatalf("expected Len=0, got %d", cache.Len())
	}

	// Set dan Get
	key1, _ := tensor.NewTensor(dtype.Float32, int64(1), int64(3), int64(4))
	val1, _ := tensor.NewTensor(dtype.Float32, int64(1), int64(3), int64(4))
	cache.Set(0, key1, val1)
	if cache.Get(0) == nil {
		t.Fatal("expected non-nil entry for layer 0")
	}
	if cache.Get(0).Key != key1 {
		t.Fatal("expected key1 in cache")
	}

	// Len setelah menambah data
	if cache.Len() != 3 {
		t.Fatalf("expected Len=3, got %d", cache.Len())
	}

	// Reset
	cache.Reset()
	if cache.Get(0) != nil {
		t.Fatal("expected nil entry after reset")
	}
	if cache.Len() != 0 {
		t.Fatalf("expected Len=0 after reset, got %d", cache.Len())
	}

	// Close
	if err := cache.Close(); err != nil {
		t.Fatalf("Close: %v", err)
	}
}
