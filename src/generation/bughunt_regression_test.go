package generation

import (
	"math"
	"math/rand"
	"testing"
)

// Temperatur/logit NaN atau +Inf tidak boleh diam-diam menghasilkan
// token arbitrer; konfigurasi dan logit harus ditolak.
func TestBughuntSamplingRejectsNonFinite(t *testing.T) {
	rng := rand.New(rand.NewSource(1))

	if err := (SamplingConfig{Temperature: math.NaN(), RepetitionPenalty: 1}).Validate(); err == nil {
		t.Fatal("Validate menerima temperatur NaN")
	}
	if err := (SamplingConfig{Temperature: math.Inf(1), RepetitionPenalty: 1}).Validate(); err == nil {
		t.Fatal("Validate menerima temperatur +Inf")
	}
	if err := (SamplingConfig{Temperature: 1, TopP: math.NaN(), RepetitionPenalty: 1}).Validate(); err == nil {
		t.Fatal("Validate menerima TopP NaN")
	}
	if err := (SamplingConfig{Temperature: 1, RepetitionPenalty: math.NaN()}).Validate(); err == nil {
		t.Fatal("Validate menerima RepetitionPenalty NaN")
	}

	if _, _, err := sampleLogits([]float64{0, 1, 2},
		SamplingConfig{Temperature: math.NaN(), RepetitionPenalty: 1}, rng); err == nil {
		t.Fatal("sampleLogits menerima temperatur NaN")
	}
	if _, _, err := sampleLogits([]float64{math.NaN(), 5, 1},
		SamplingConfig{Temperature: 0, RepetitionPenalty: 1}, rng); err == nil {
		t.Fatal("greedy menerima logit pertama NaN")
	}
	if _, _, err := sampleLogits([]float64{math.Inf(1), 5, 1},
		SamplingConfig{Temperature: 1, RepetitionPenalty: 1}, rng); err == nil {
		t.Fatal("sampling menerima logit +Inf")
	}
	// Logit -Inf (token ter-mask) tetap sah bila ada nilai finite.
	id, _, err := sampleLogits([]float64{math.Inf(-1), 5, 1},
		SamplingConfig{Temperature: 0, RepetitionPenalty: 1}, rng)
	if err != nil || id != 1 {
		t.Fatalf("greedy dengan satu -Inf: id=%d err=%v, want 1/nil", id, err)
	}
}
