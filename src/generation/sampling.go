package generation

import (
	"fmt"
	"math"
	"math/rand"
	"sort"

	"github.com/adhitiad/gotorch/src/errs"
)

// SamplingConfig mengonfigurasi strategi sampling untuk generation.
type SamplingConfig struct {
	// Temperature mengontrol randomness: <1 lebih deterministik, >1 lebih acak.
	// Tepat 0 berarti greedy decoding (argmax deterministik, independen dari
	// seed). Negatif tidak valid.
	Temperature float64
	// TopK membatasi sampling pada tepat K token teratas. 0 atau negatif
	// berarti nonaktif. Token yang seri pada ambang dipotong oleh indeks
	// (tie-break indeks terkecil lebih dulu), jadi tepat K token tersisa.
	TopK int
	// TopP (nucleus sampling) membatasi sampling pada nucleus terkecil
	// dengan massa probabilitas kumulatif >= TopP (token yang membuat
	// massa mencapai TopP ikut dipertahankan). 0 atau negatif berarti
	// nonaktif; rentang valid (0,1].
	TopP float64
	// RepetitionPenalty menurunkan probabilitas token yang sudah muncul.
	// 1.0 berarti nonaktif. >1.0 menurunkan probabilitas token terulang.
	RepetitionPenalty float64
	// Seed adalah seed RNG sampling. 0 di NewGenerator berarti default 42.
	// Dengan seed yang sama, urutan sampling dapat direproduksi persis;
	// mode greedy (Temperature 0) deterministik terlepas dari seed.
	Seed int64
}

// DefaultSamplingConfig mengembalikan konfigurasi sampling default.
func DefaultSamplingConfig() SamplingConfig {
	return SamplingConfig{
		Temperature:       1.0,
		TopK:              0,
		TopP:              0.0,
		RepetitionPenalty: 1.0,
		Seed:              42,
	}
}

// Validate memeriksa konfigurasi sampling.
func (c SamplingConfig) Validate() error {
	if math.IsNaN(c.Temperature) || math.IsInf(c.Temperature, 0) {
		return fmt.Errorf("%w: temperature %v is not finite", errs.ErrInvalidArgument, c.Temperature)
	}
	if c.Temperature < 0 {
		return fmt.Errorf("%w: temperature harus non-negatif (0 berarti greedy)", errs.ErrInvalidArgument)
	}
	if math.IsNaN(c.TopP) || math.IsInf(c.TopP, 0) || c.TopP < 0 || c.TopP > 1 {
		return fmt.Errorf("%w: topP harus dalam rentang [0,1]", errs.ErrInvalidArgument)
	}
	if math.IsNaN(c.RepetitionPenalty) || math.IsInf(c.RepetitionPenalty, 0) {
		return fmt.Errorf("%w: repetitionPenalty %v is not finite", errs.ErrInvalidArgument, c.RepetitionPenalty)
	}
	if c.RepetitionPenalty <= 0 {
		return fmt.Errorf("%w: repetitionPenalty harus positif", errs.ErrInvalidArgument)
	}
	return nil
}

// GenerationResult adalah hasil dari satu langkah generation.
type GenerationResult struct {
	// TokenID adalah ID token yang dihasilkan.
	TokenID int64
	// Token adalah representasi string token (jika tersedia).
	Token string
	// LogProb adalah log probabilitas token yang dihasilkan menurut
	// distribusi sampling final (setelah temperature/top-k/top-p).
	LogProb float64
}

// StopCondition mengecek apakah generation harus berhenti.
type StopCondition func(tokenID int64, token string, generated []int64) bool

// StopOnToken membuat stop condition yang berhenti saat token tertentu muncul.
func StopOnToken(tokenIDs ...int64) StopCondition {
	tokenSet := make(map[int64]bool, len(tokenIDs))
	for _, id := range tokenIDs {
		tokenSet[id] = true
	}
	return func(tokenID int64, _ string, _ []int64) bool {
		return tokenSet[tokenID]
	}
}

// StopOnMaxTokens membuat stop condition yang berhenti setelah N token dihasilkan.
func StopOnMaxTokens(maxTokens int) StopCondition {
	return func(_ int64, _ string, generated []int64) bool {
		return len(generated) >= maxTokens
	}
}

// CompositeStopCondition menggabungkan beberapa stop condition dengan OR.
func CompositeStopCondition(conditions ...StopCondition) StopCondition {
	return func(tokenID int64, token string, generated []int64) bool {
		for _, cond := range conditions {
			if cond(tokenID, token, generated) {
				return true
			}
		}
		return false
	}
}

// sampleLogits memilih satu token dari values (logits) menurut cfg.
// Temperature 0 berarti greedy deterministik. Urutan filter mengikuti
// konvensi umum: temperature scaling, top-k, lalu top-p di atas distribusi
// yang sudah terfilter. rng wajib non-nil untuk jalur sampling; jalur
// greedy tidak mengonsumsinya.
func sampleLogits(values []float64, cfg SamplingConfig, rng *rand.Rand) (int64, float64, error) {
	if err := cfg.Validate(); err != nil {
		return 0, 0, err
	}
	if len(values) == 0 {
		return 0, 0, fmt.Errorf("%w: sampling requires at least one logit", errs.ErrInvalidArgument)
	}
	// NaN/+Inf pada logit membuat perbandingan dan softmax degenerat
	// secara diam-diam (token arbitrer); -Inf tetap sah sebagai mask
	// selama ada nilai finite.
	hasFinite := false
	for _, v := range values {
		if math.IsNaN(v) || math.IsInf(v, 1) {
			return 0, 0, fmt.Errorf("%w: sampling logit %v is not finite", errs.ErrInvalidArgument, v)
		}
		if !math.IsInf(v, -1) {
			hasFinite = true
		}
	}
	if !hasFinite {
		return 0, 0, fmt.Errorf("%w: sampling requires at least one finite logit", errs.ErrInvalidArgument)
	}
	var probs, logProbs []float64
	_, logProbs = softmaxLogProbs(values)
	if cfg.Temperature == 0 {
		best := 0
		for i := range values {
			if values[i] > values[best] {
				best = i
			}
		}
		return int64(best), logProbs[best], nil
	}
	if rng == nil {
		return 0, 0, fmt.Errorf("%w: sampling requires a non-nil RNG", errs.ErrInvalidArgument)
	}
	scaled := append([]float64(nil), values...)
	if cfg.Temperature != 1.0 {
		invTemp := 1.0 / cfg.Temperature
		for i := range scaled {
			scaled[i] *= invTemp
		}
	}
	// Skala temperatur dapat meng-overflow logit finite menjadi
	// +/-Inf/NaN (temperatur mungil): itu kegagalan eksplisit, bukan
	// distribusi degenerat yang diam-diam memilih token terakhir.
	// -Inf yang memang berasal dari input tetap sah (probabilitas 0).
	for i, v := range scaled {
		if math.IsNaN(v) || (math.IsInf(v, 0) && !math.IsInf(values[i], 0)) {
			return 0, 0, fmt.Errorf("%w: sampling logits overflow after temperature scaling", errs.ErrInvalidArgument)
		}
	}
	if cfg.TopK > 0 && cfg.TopK < len(scaled) {
		applyTopK(scaled, cfg.TopK)
	}
	if cfg.TopP > 0 && cfg.TopP < 1.0 {
		applyTopP(scaled, cfg.TopP)
	}
	probs, logProbs = softmaxLogProbs(scaled)
	randVal := rng.Float64()
	selectedID := pickByCumulative(probs, randVal)
	return selectedID, logProbs[selectedID], nil
}

// pickByCumulative memilih indeks berdasarkan nilai acak dalam
// [0,1) terhadap interval kumulatif probabilitas [prev, curr).
// Perbandingan ketat (<) memastikan token berprobabilitas nol
// tidak pernah terpilih pada randVal == 0 (kumulatif tetap 0),
// dan fallback untuk total yang ter-rounding di bawah 1 adalah
// token positif terakhir, bukan token terakhir apa pun (regresi C8).
func pickByCumulative(probs []float64, randVal float64) int64 {
	cumulative := 0.0
	lastPositive := int64(len(probs) - 1)
	for i, p := range probs {
		if p > 0 {
			lastPositive = int64(i)
		}
		cumulative += p
		if randVal < cumulative {
			return int64(i)
		}
	}
	return lastPositive
}

// softmaxLogProbs menghitung probabilitas dan log-probabilitas yang stabil
// secara numerik (pengurangan maksimum).
func softmaxLogProbs(values []float64) ([]float64, []float64) {
	maxVal := values[0]
	for _, v := range values {
		if v > maxVal {
			maxVal = v
		}
	}
	probs := make([]float64, len(values))
	logProbs := make([]float64, len(values))
	sum := 0.0
	for i, v := range values {
		probs[i] = math.Exp(v - maxVal)
		sum += probs[i]
	}
	logSum := math.Log(sum)
	for i := range probs {
		probs[i] /= sum
		// log-probabilitas langsung dari log-sum-exp: tetap finite
		// untuk logit yang probabilitasnya underflow ke 0.
		logProbs[i] = (values[i] - maxVal) - logSum
	}
	return probs, logProbs
}

// sortedTokenOrder mengembalikan indeks token terurut menurun berdasarkan
// nilai, tie-break indeks terkecil lebih dulu (deterministik).
func sortedTokenOrder(values []float64) []int {
	order := make([]int, len(values))
	for i := range order {
		order[i] = i
	}
	sort.Slice(order, func(a, b int) bool {
		if values[order[a]] != values[order[b]] {
			return values[order[a]] > values[order[b]]
		}
		return order[a] < order[b]
	})
	return order
}

// applyTopK menyisakan tepat k token teratas di values (in-place), sisanya
// diatur ke -Inf.
func applyTopK(values []float64, k int) {
	order := sortedTokenOrder(values)
	keep := make(map[int]bool, k)
	for _, idx := range order[:k] {
		keep[idx] = true
	}
	for i := range values {
		if !keep[i] {
			values[i] = math.Inf(-1)
		}
	}
}

// applyTopP menyisakan nucleus terkecil dengan massa kumulatif >= p
// (termasuk token yang membuat massa mencapai ambang), sisanya -Inf.
func applyTopP(values []float64, p float64) {
	probs, _ := softmaxLogProbs(values)
	order := sortedTokenOrder(values)
	keep := make(map[int]bool)
	cumulative := 0.0
	for _, idx := range order {
		keep[idx] = true
		cumulative += probs[idx]
		if cumulative >= p {
			break
		}
	}
	for i := range values {
		if !keep[i] {
			values[i] = math.Inf(-1)
		}
	}
}
