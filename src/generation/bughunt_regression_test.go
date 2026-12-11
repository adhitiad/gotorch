package generation

import (
	"errors"
	"math"
	"math/rand"
	"testing"

	"github.com/adhitiad/gotorch/src/errs"
	"github.com/adhitiad/gotorch/src/tensor"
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

// Temperatur mungil yang mengalikan logit finite menjadi +/-Inf harus
// ditolak eksplisit, bukan menghasilkan distribusi NaN yang secara
// diam-diam selalu memilih token terakhir.
func TestBughuntSamplingRejectsTemperatureOverflow(t *testing.T) {
	rng := rand.New(rand.NewSource(1))
	if _, _, err := sampleLogits([]float64{1e307, 0},
		SamplingConfig{Temperature: 1e-300, RepetitionPenalty: 1}, rng); !errors.Is(err, errs.ErrInvalidArgument) {
		t.Fatalf("sampleLogits overflow temperatur: err=%v want ErrInvalidArgument", err)
	}
}

// TrySet/Append legacy menolak pasangan K/V dengan panjang sequence
// berbeda (sebelumnya tersimpan lalu panic di SliceRange), sementara
// bentuk trailing yang berbeda faktorisasi tetap sah.
func TestBughuntKVCacheLegacyRejectsMismatchedSeqLengths(t *testing.T) {
	cache := NewKVCache(1)
	defer cache.Close()
	key, err := tensor.From([]float32{1, 2, 3, 4}, 1, 2, 2)
	if err != nil {
		t.Fatal(err)
	}
	value, err := tensor.From([]float32{1}, 1, 1, 1)
	if err != nil {
		t.Fatal(err)
	}
	if err := cache.TrySet(0, key, value); !errors.Is(err, errs.ErrInvalidShape) {
		t.Fatalf("TrySet mismatch seq: err=%v want ErrInvalidShape", err)
	}
	// Pada error kepemilikan tetap di pemanggil.
	_ = key.Close()
	_ = value.Close()

	key2, err := tensor.From([]float32{1, 2, 3, 4}, 1, 2, 2)
	if err != nil {
		t.Fatal(err)
	}
	value2, err := tensor.From([]float32{1}, 1, 1, 1)
	if err != nil {
		t.Fatal(err)
	}
	if err := cache.Append(0, key2, value2); !errors.Is(err, errs.ErrInvalidShape) {
		t.Fatalf("Append mismatch seq: err=%v want ErrInvalidShape", err)
	}
	_ = key2.Close()
	_ = value2.Close()
}
