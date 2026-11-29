// Package generation menyediakan autoregressive generation dengan KV cache,
// berbagai strategi sampling, dan pembatalan konteks.
package generation

import (
	"context"
	"fmt"
	"math"
	"math/rand"
	"sort"

	"github.com/adhitiad/gotorch/src/dtype"
	"github.com/adhitiad/gotorch/src/errs"
	"github.com/adhitiad/gotorch/src/tensor"
)

// kvPair adalah pasangan indeks-nilai untuk sorting.
type kvPair struct {
	idx int
	val float32
}

// KVCacheEntry menyimpan key dan value untuk satu layer pada satu posisi.
type KVCacheEntry struct {
	Key   *tensor.Tensor
	Value *tensor.Tensor
}

// KVCache menyimpan state key-value untuk inferensi autoregressive.
// Setiap layer memiliki entri cache sendiri. Cache memungkinkan inferensi
// bertahap tanpa menghitung ulang key dan value untuk token yang sudah diproses.
type KVCache struct {
	layers []*KVCacheEntry
}

// NewKVCache membuat cache kosong dengan jumlah layer yang ditentukan.
func NewKVCache(numLayers int) *KVCache {
	return &KVCache{
		layers: make([]*KVCacheEntry, numLayers),
	}
}

// Len mengembalikan jumlah token yang sudah dicache per layer.
func (c *KVCache) Len() int {
	if c == nil || len(c.layers) == 0 || c.layers[0] == nil {
		return 0
	}
	key := c.layers[0].Key
	if key == nil {
		return 0
	}
	metadata, err := key.Metadata()
	if err != nil {
		return 0
	}
	dims := metadata.Shape().Dims()
	if len(dims) < 2 {
		return 0
	}
	return int(dims[1]) // dimensi ke-1 adalah sequence length
}

// Reset mengosongkan seluruh cache.
func (c *KVCache) Reset() {
	if c == nil {
		return
	}
	for i := range c.layers {
		if c.layers[i] != nil {
			if c.layers[i].Key != nil {
				_ = c.layers[i].Key.Close()
			}
			if c.layers[i].Value != nil {
				_ = c.layers[i].Value.Close()
			}
		}
	}
	c.layers = make([]*KVCacheEntry, len(c.layers))
}

// Get mengembalikan entry cache untuk layer tertentu.
func (c *KVCache) Get(layer int) *KVCacheEntry {
	if c == nil || layer < 0 || layer >= len(c.layers) {
		return nil
	}
	return c.layers[layer]
}

// Set menyimpan key dan value untuk layer tertentu.
func (c *KVCache) Set(layer int, key, value *tensor.Tensor) {
	if c == nil || layer < 0 || layer >= len(c.layers) {
		return
	}
	if c.layers[layer] == nil {
		c.layers[layer] = &KVCacheEntry{}
	}
	// Tutup tensor lama jika ada
	if c.layers[layer].Key != nil {
		_ = c.layers[layer].Key.Close()
	}
	if c.layers[layer].Value != nil {
		_ = c.layers[layer].Value.Close()
	}
	c.layers[layer].Key = key
	c.layers[layer].Value = value
}

// Close menutup semua tensor dalam cache.
func (c *KVCache) Close() error {
	if c == nil {
		return nil
	}
	var firstErr error
	for i := range c.layers {
		if c.layers[i] != nil {
			if c.layers[i].Key != nil {
				if err := c.layers[i].Key.Close(); err != nil && firstErr == nil {
					firstErr = err
				}
			}
			if c.layers[i].Value != nil {
				if err := c.layers[i].Value.Close(); err != nil && firstErr == nil {
					firstErr = err
				}
			}
		}
	}
	return firstErr
}

// SamplingConfig mengonfigurasi strategi sampling untuk generation.
type SamplingConfig struct {
	// Temperature mengontrol randomness: <1 lebih deterministik, >1 lebih acak.
	// 0 atau negatif berarti greedy decoding.
	Temperature float64
	// TopK membatasi sampling pada K token teratas. 0 atau negatif berarti nonaktif.
	TopK int
	// TopP (nucleus sampling) membatasi sampling pada token dengan probabilitas
	// kumulatif <= P. 0 atau negatif berarti nonaktif.
	TopP float64
	// RepetitionPenalty menurunkan probabilitas token yang sudah muncul.
	// 1.0 berarti nonaktif. >1.0 menurunkan probabilitas token terulang.
	RepetitionPenalty float64
	// Seed untuk RNG sampling. 0 berarti menggunakan RNG default.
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
	if c.Temperature < 0 {
		return fmt.Errorf("%w: temperature harus non-negatif", errs.ErrInvalidArgument)
	}
	if c.TopP < 0 || c.TopP > 1 {
		return fmt.Errorf("%w: topP harus dalam rentang [0,1]", errs.ErrInvalidArgument)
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
	// LogProb adalah log probabilitas token yang dihasilkan.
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

// Generator melakukan autoregressive generation dengan KV cache.
type Generator struct {
	// ForwardFn adalah fungsi forward model yang menerima input tokens dan KV cache,
	// kemudian mengembalikan logits dan cache yang diperbarui.
	ForwardFn func(ctx context.Context, inputIDs []int64, cache *KVCache) (logits *tensor.Tensor, newCache *KVCache, err error)
	// Config adalah konfigurasi sampling.
	Config SamplingConfig
	// RNG adalah generator angka acak untuk sampling.
	RNG *rand.Rand
	// TokenToString mengubah token ID menjadi string (opsional).
	TokenToString func(id int64) string
}

// NewGenerator membuat generator baru.
func NewGenerator(forwardFn func(ctx context.Context, inputIDs []int64, cache *KVCache) (*tensor.Tensor, *KVCache, error), config SamplingConfig) *Generator {
	if config.Seed == 0 {
		config.Seed = 42
	}
	return &Generator{
		ForwardFn: forwardFn,
		Config:    config,
		RNG:       rand.New(rand.NewSource(config.Seed)),
	}
}

// Generate menghasilkan token secara autoregressive hingga stop condition terpenuhi.
func (g *Generator) Generate(ctx context.Context, promptIDs []int64, stop StopCondition) ([]GenerationResult, error) {
	if g == nil || g.ForwardFn == nil {
		return nil, fmt.Errorf("%w: generator atau forward function tidak diinisialisasi", errs.ErrInvalidArgument)
	}
	if err := ctx.Err(); err != nil {
		return nil, err
	}

	cache := NewKVCache(0) // akan diinisialisasi pada forward pertama
	var results []GenerationResult
	generated := make([]int64, 0)
	inputIDs := make([]int64, len(promptIDs))
	copy(inputIDs, promptIDs)

	for {
		if err := ctx.Err(); err != nil {
			cache.Close()
			return nil, err
		}

		// Forward pass dapatkan logits untuk posisi terakhir
		logits, newCache, err := g.ForwardFn(ctx, inputIDs, cache)
		if err != nil {
			cache.Close()
			return nil, fmt.Errorf("%w: forward gagal: %v", errs.ErrInvalidState, err)
		}
		if cache.Len() == 0 {
			cache = newCache
		} else {
			cache.Close()
			cache = newCache
		}

		// Ambil logits untuk posisi terakhir
		lastLogits, err := g.sliceLast(logits)
		if err != nil {
			logits.Close()
			cache.Close()
			return nil, err
		}
		logits.Close()

		// Terapkan repetition penalty
		if g.Config.RepetitionPenalty != 1.0 && len(generated) > 0 {
			if err := g.applyRepetitionPenalty(lastLogits, generated); err != nil {
				lastLogits.Close()
				cache.Close()
				return nil, err
			}
		}

		// Sampling
		tokenID, logProb, err := g.sample(lastLogits)
		lastLogits.Close()
		if err != nil {
			cache.Close()
			return nil, err
		}

		// Buat hasil
		tokenStr := ""
		if g.TokenToString != nil {
			tokenStr = g.TokenToString(tokenID)
		}
		result := GenerationResult{
			TokenID: tokenID,
			Token:   tokenStr,
			LogProb: logProb,
		}
		results = append(results, result)
		generated = append(generated, tokenID)

		// Cek stop condition
		if stop(tokenID, tokenStr, generated) {
			break
		}

		// Siapkan input untuk langkah berikutnya
		inputIDs = []int64{tokenID}
	}

	cache.Close()
	return results, nil
}

// sliceLast mengambil logits untuk posisi terakhir dari tensor [batch, seq, vocab].
func (g *Generator) sliceLast(logits *tensor.Tensor) (*tensor.Tensor, error) {
	metadata, err := logits.Metadata()
	if err != nil {
		return nil, err
	}
	dims := metadata.Shape().Dims()
	if len(dims) < 2 {
		return nil, fmt.Errorf("%w: logits harus memiliki setidaknya 2 dimensi", errs.ErrInvalidShape)
	}
	vocabSize := dims[len(dims)-1]
	lastSeqIdx := dims[len(dims)-2] - 1

	flat := make([]float32, vocabSize)
	for i := int64(0); i < vocabSize; i++ {
		indices := make([]int64, len(dims))
		indices[len(dims)-2] = lastSeqIdx
		indices[len(dims)-1] = i
		val, err := tensor.At[float32](logits, indices...)
		if err != nil {
			return nil, err
		}
		flat[i] = val
	}

	result, err := tensor.NewTensor(dtype.Float32, vocabSize)
	if err != nil {
		return nil, err
	}
	if err := tensor.Write(result, flat); err != nil {
		_ = result.Close()
		return nil, err
	}
	return result, nil
}

// applyRepetitionPenalty menurunkan probabilitas token yang sudah muncul.
func (g *Generator) applyRepetitionPenalty(logits *tensor.Tensor, generated []int64) error {
	penalty := float32(g.Config.RepetitionPenalty)
	seen := make(map[int64]bool)
	for _, id := range generated {
		seen[id] = true
	}

	metadata, err := logits.Metadata()
	if err != nil {
		return err
	}
	dims := metadata.Shape().Dims()
	vocabSize := dims[len(dims)-1]

	// Baca semua nilai, modifikasi, lalu tulis kembali
	values, err := tensor.Read[float32](logits)
	if err != nil {
		return err
	}
	for id := range seen {
		if id < 0 || id >= vocabSize {
			continue
		}
		val := values[id]
		if val > 0 {
			val = val / penalty
		} else {
			val = val * penalty
		}
		values[id] = val
	}
	return tensor.Write(logits, values)
}

// sample melakukan sampling dari logits sesuai konfigurasi.
func (g *Generator) sample(logits *tensor.Tensor) (int64, float64, error) {
	metadata, err := logits.Metadata()
	if err != nil {
		return 0, 0, err
	}
	dims := metadata.Shape().Dims()
	vocabSize := dims[len(dims)-1]

	values, err := tensor.Read[float32](logits)
	if err != nil {
		return 0, 0, err
	}

	// Terapkan temperature
	if g.Config.Temperature > 0 && g.Config.Temperature != 1.0 {
		invTemp := float32(1.0 / g.Config.Temperature)
		for i := range values {
			values[i] = values[i] * invTemp
		}
	}

	// Terapkan top-k
	if g.Config.TopK > 0 && g.Config.TopK < int(vocabSize) {
		values = g.topK(values, g.Config.TopK)
	}

	// Terapkan top-p
	if g.Config.TopP > 0 && g.Config.TopP < 1.0 {
		values = g.topP(values, g.Config.TopP)
	}

	// Hitung probabilitas
	probs, logProbs := g.softmax(values)

	// Sample
	randVal := g.RNG.Float64()
	cumProb := 0.0
	selectedID := int64(vocabSize - 1)
	for i, p := range probs {
		cumProb += float64(p)
		if randVal <= cumProb {
			selectedID = int64(i)
			break
		}
	}

	return selectedID, logProbs[selectedID], nil
}

// topK mempertahankan hanya K nilai terbesar, siswa di-set ke -inf.
func (g *Generator) topK(values []float32, k int) []float32 {
	result := make([]float32, len(values))
	copy(result, values)

	// Temukan k nilai terbesar
	kvs := make([]kvPair, len(result))
	for i, v := range result {
		kvs[i] = kvPair{i, v}
	}
	sort.Slice(kvs, func(i, j int) bool {
		return kvs[i].val > kvs[j].val
	})
	threshold := kvs[k-1].val

	for i := range result {
		if result[i] < threshold {
			result[i] = -1e9
		}
	}
	return result
}

// topP mempertahankan token dengan probabilitas kumulatif <= p.
func (g *Generator) topP(values []float32, p float64) []float32 {
	result := make([]float32, len(values))
	copy(result, values)

	// Urutkan menurun
	kvs := make([]kvPair, len(result))
	for i, v := range result {
		kvs[i] = kvPair{i, v}
	}
	sort.Slice(kvs, func(i, j int) bool {
		return kvs[i].val > kvs[j].val
	})

	// Hitung probabilitas kumulatif
	probs := g.softmaxValues(kvs)
	cumProb := 0.0
	cutoffIdx := len(kvs)
	for i, p := range probs {
		cumProb += float64(p)
		if cumProb >= float64(p) {
			cutoffIdx = i + 1
			break
		}
	}

	// Set -inf untuk token di luar cutoff
	threshold := kvs[cutoffIdx-1].val
	for i := range result {
		if result[i] < threshold {
			result[i] = -1e9
		}
	}
	return result
}

// softmaxValues menghitung probabilitas dari nilai yang sudah diurutkan.
func (g *Generator) softmaxValues(kvs []kvPair) []float32 {
	maxVal := kvs[0].val
	for _, kv := range kvs {
		if kv.val > maxVal {
			maxVal = kv.val
		}
	}

	var sum float64
	probs := make([]float32, len(kvs))
	for i, kv := range kvs {
		probs[i] = float32(math.Exp(float64(kv.val - maxVal)))
		sum += float64(probs[i])
	}
	for i := range probs {
		probs[i] = float32(float64(probs[i]) / sum)
	}
	return probs
}

// softmax menghitung probabilitas dan log-probabilitas.
func (g *Generator) softmax(values []float32) ([]float32, []float64) {
	maxVal := values[0]
	for _, v := range values {
		if v > maxVal {
			maxVal = v
		}
	}

	var sum float64
	probs := make([]float32, len(values))
	logProbs := make([]float64, len(values))
	for i, v := range values {
		probs[i] = float32(math.Exp(float64(v - maxVal)))
		sum += float64(probs[i])
	}
	for i := range probs {
		probs[i] = float32(float64(probs[i]) / sum)
		logProbs[i] = math.Log(float64(probs[i]))
	}
	return probs, logProbs
}
