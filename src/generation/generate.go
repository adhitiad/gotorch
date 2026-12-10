package generation

import (
	"context"
	"fmt"
	"math/rand"

	"github.com/adhitiad/gotorch/src/dtype"
	"github.com/adhitiad/gotorch/src/errs"
	"github.com/adhitiad/gotorch/src/observability"
	"github.com/adhitiad/gotorch/src/tensor"
)

// Generator melakukan autoregressive generation dengan KV cache.
//
// Determinisme: Temperature==0 (greedy) selalu deterministik. Jalur
// sampling menggunakan RNG dari NewGenerator; seed 0 berarti 42, dan
// Generator dengan seed sama menghasilkan urutan token yang sama untuk
// ForwardFn dan prompt yang sama. RNG tidak aman untuk pemakaian
// Generator yang sama dari banyak goroutine secara bersamaan.
// Nilai nol tidak valid; gunakan NewGenerator. Generator tidak boleh
// disalin setelah penggunaan pertama.
type Generator struct {
	// ForwardFn adalah fungsi forward model yang menerima input tokens dan KV cache,
	// kemudian mengembalikan logits dan cache yang diperbarui. Logits harus
	// berbentuk [batch, sequence, vocab] dengan batch efektif 1 (dimensi
	// batch lain harus berukuran 1), dtype float32 atau float64. Mengembalikan
	// cache nil berarti mempertahankan cache sebelumnya. Cache yang
	// dikembalikan kepemilikannya berpindah ke Generator (cache lama
	// ditutup saat digantikan).
	ForwardFn func(ctx context.Context, inputIDs []int64, cache *KVCache) (logits *tensor.Tensor, newCache *KVCache, err error)
	// Config adalah konfigurasi sampling. Divalidasi pada setiap panggilan
	// Generate/GenerateStream.
	Config SamplingConfig
	// RNG adalah generator angka acak untuk sampling. Nil berarti RNG
	// deterministik default (seed 42) dibuat saat generation dimulai.
	RNG *rand.Rand
	// MaxNewTokens adalah batas keras internal jumlah token baru; 0 berarti
	// tanpa batas internal (hanya stop condition yang menghentikan).
	// Nilai negatif ditolak.
	MaxNewTokens int
	// CachePolicy membatasi KV cache satu stream generation. Zero value
	// berarti cache tak terbatas dengan kebijakan reject.
	CachePolicy CachePolicy
	// NumCacheLayers adalah jumlah layer cache yang dialokasikan Generator
	// untuk satu stream. Nol berarti perilaku lama: cache tanpa layer
	// (ForwardFn boleh mengembalikan cache pengganti miliknya lewat nilai
	// newCache). ForwardFn yang menulis K/V ke cache milik Generator harus
	// disetel dengan jumlah layer modelnya agar mirror/prefix bekerja.
	NumCacheLayers int
	// BlockAllocator, bila diisi, membuat cache stream memakai storage blok
	// tensor (T30.2) dari allocator bersama: blok di-lease sebelum ditulis,
	// batas MaxBlocks/budget allocator ditegakkan sebelum alokasi, dan
	// snapshot prefix berbagi lease. Tidak boleh digabung dengan
	// CachePolicy.Budget (budget sepenuhnya milik allocator).
	BlockAllocator *KVBlockAllocator
	// PrefixCache adalah cache prefix/KV opsional. Hanya aman bila ForwardFn
	// benar-benar memakai dan memperbarui state KV cache; jangan aktifkan
	// untuk ForwardFn full-recompute yang mengabaikan cache.
	PrefixCache *PrefixCache
	// PrefixCacheKey adalah identitas semantik untuk reuse prefix cache.
	// Bila PrefixCache diset dan kunci tidak terbukti, reuse dilewati.
	PrefixCacheKey PrefixCacheKey
	// PrefillChunkSize membagi prompt prefill menjadi chunk bounded. Nol
	// berarti prefill sekaligus. Hanya aman untuk ForwardFn yang memakai/memperbarui KV cache.
	PrefillChunkSize int
	// TokenToString mengubah token ID menjadi string (opsional).
	TokenToString func(id int64) string
	// Tracer, bila diisi, merekam satu span per panggilan ForwardFn:
	// panggilan prompt sebagai prefill dan panggilan token tunggal
	// sesudahnya sebagai decode. Nil berarti ForwardFn dipanggil dengan
	// konteks asli tanpa span dan tanpa overhead tracing.
	Tracer *observability.Tracer
}

// NewGenerator membuat generator baru. Seed 0 pada config dinormalisasi
// menjadi 42 agar sampling dapat direproduksi.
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

// Generate menghasilkan token secara autoregressive hingga stop condition
// terpenuhi atau MaxNewTokens tercapai.
func (g *Generator) Generate(ctx context.Context, promptIDs []int64, stop StopCondition) ([]GenerationResult, error) {
	return g.GenerateStream(ctx, promptIDs, stop, nil)
}

// GenerateStream seperti Generate tetapi memanggil emit untuk setiap
// token segera setelah dihasilkan (streaming sinkron pada goroutine
// pemanggil). Emit nil berarti tanpa streaming. Kegagalan emit
// menghentikan generation dan mengembalikan error pembungkusnya.
// Stop condition wajib non-nil; gunakan StopOnMaxTokens atau
// MaxNewTokens untuk membatasi jumlah token.
func (g *Generator) GenerateStream(ctx context.Context, promptIDs []int64, stop StopCondition, emit func(GenerationResult) error) ([]GenerationResult, error) {
	if g == nil || g.ForwardFn == nil {
		return nil, fmt.Errorf("%w: generator atau forward function tidak diinisialisasi", errs.ErrInvalidArgument)
	}
	if ctx == nil {
		return nil, fmt.Errorf("%w: nil context", errs.ErrInvalidArgument)
	}
	if stop == nil {
		return nil, fmt.Errorf("%w: stop condition must not be nil", errs.ErrInvalidArgument)
	}
	if g.MaxNewTokens < 0 {
		return nil, fmt.Errorf("%w: MaxNewTokens %d must not be negative", errs.ErrInvalidArgument, g.MaxNewTokens)
	}
	if g.NumCacheLayers < 0 {
		return nil, fmt.Errorf("%w: NumCacheLayers %d must not be negative", errs.ErrInvalidArgument, g.NumCacheLayers)
	}
	if g.PrefillChunkSize < 0 {
		return nil, fmt.Errorf("%w: PrefillChunkSize %d must not be negative", errs.ErrInvalidArgument, g.PrefillChunkSize)
	}
	if g.BlockAllocator != nil && g.CachePolicy.Budget != nil {
		return nil, fmt.Errorf("%w: BlockAllocator cannot be combined with CachePolicy.Budget", errs.ErrInvalidArgument)
	}
	if err := g.Config.Validate(); err != nil {
		return nil, err
	}
	if err := g.CachePolicy.Validate(); err != nil {
		return nil, err
	}
	policy := g.CachePolicy.normalized()
	if g.RNG == nil {
		g.RNG = rand.New(rand.NewSource(42))
	}
	if err := ctx.Err(); err != nil {
		return nil, err
	}

	var cache *KVCache
	var err error
	if g.BlockAllocator != nil {
		cache, err = NewKVCacheWithBlockAllocator(g.NumCacheLayers, policy, g.BlockAllocator)
	} else {
		cache, err = NewKVCacheWithPolicy(g.NumCacheLayers, policy)
	}
	if err != nil {
		return nil, err
	}
	// Tutup cache yang aktif saat GenerateStream kembali; ForwardFn boleh
	// mengganti cache, dan cache pengganti tetap menjadi milik generator.
	defer func() { _ = cache.Close() }()
	var results []GenerationResult
	generated := make([]int64, 0)
	inputIDs := make([]int64, len(promptIDs))
	copy(inputIDs, promptIDs)
	if g.PrefixCache != nil {
		if seeded, n, ok := g.prefixCacheGetLongest(promptIDs); ok {
			_ = cache.Close()
			cache = seeded
			cache.maxSeqLen = policy.Capacity
			cache.policy = policy
			inputIDs = append([]int64(nil), promptIDs[n:]...)
		}
	}

	prefillChunked := false
	for {
		if err := ctx.Err(); err != nil {
			return nil, err
		}
		// Chunked prefill: proses prompt panjang bertahap saat belum ada token output.
		if !prefillChunked && len(generated) == 0 && g.PrefillChunkSize > 0 && len(inputIDs) > g.PrefillChunkSize {
			for start := 0; start+g.PrefillChunkSize < len(inputIDs); start += g.PrefillChunkSize {
				if err := ctx.Err(); err != nil {
					return nil, err
				}
				end := start + g.PrefillChunkSize
				chunk := inputIDs[start:end]
				if err := prepareCache(cache, policy, len(chunk)); err != nil {
					return nil, err
				}
				var l *tensor.Tensor
				var nc *KVCache
				var ferr error
				ctx, l, nc, ferr = g.forwardTraced(ctx, observability.StagePrefill, chunk, cache)
				err := ferr
				if err != nil {
					return nil, fmt.Errorf("%w: forward gagal: %w", errs.ErrInvalidState, err)
				}
				if l != nil {
					_ = l.Close()
				}
				if nc != nil && nc != cache {
					cache.Close()
					cache = nc
				}
				if end+g.PrefillChunkSize >= len(inputIDs) {
					inputIDs = append([]int64(nil), inputIDs[end:]...)
					prefillChunked = true
					break
				}
			}
			if len(inputIDs) == 0 {
				return nil, fmt.Errorf("%w: empty prefill chunk state", errs.ErrInvalidState)
			}
			prefillChunked = true
		}
		if err := prepareCache(cache, policy, len(inputIDs)); err != nil {
			return nil, err
		}
		forwardStage := observability.StageDecode
		if len(generated) == 0 {
			forwardStage = observability.StagePrefill
		}
		var logits *tensor.Tensor
		var newCache *KVCache
		var ferr error
		ctx, logits, newCache, ferr = g.forwardTraced(ctx, forwardStage, inputIDs, cache)
		err := ferr
		if err != nil {
			return nil, fmt.Errorf("%w: forward gagal: %w", errs.ErrInvalidState, err)
		}
		if newCache != nil && newCache != cache {
			cache.Close()
			cache = newCache
		}
		if g.PrefixCache != nil && len(generated) == 0 {
			g.prefixCachePut(promptIDs, cache)
		}
		lastLogits, err := sliceLastLogits(logits)
		if logits != nil {
			_ = logits.Close()
		}
		if err != nil {
			return nil, err
		}
		if g.Config.RepetitionPenalty != 1.0 && len(generated) > 0 {
			applyRepetitionPenalty(lastLogits, generated, g.Config.RepetitionPenalty)
		}
		tokenID, logProb, err := sampleLogits(lastLogits, g.Config, g.RNG)
		if err != nil {
			return nil, err
		}
		tokenStr := ""
		if g.TokenToString != nil {
			tokenStr = g.TokenToString(tokenID)
		}
		result := GenerationResult{TokenID: tokenID, Token: tokenStr, LogProb: logProb}
		results = append(results, result)
		generated = append(generated, tokenID)
		if emit != nil {
			if err := emit(result); err != nil {
				return nil, fmt.Errorf("%w: emit token: %w", errs.ErrInvalidState, err)
			}
		}
		if stop(tokenID, tokenStr, generated) {
			break
		}
		if g.MaxNewTokens > 0 && len(generated) >= g.MaxNewTokens {
			break
		}
		inputIDs = []int64{tokenID}
	}
	return results, nil
}

// prefixCacheGetLongest memilih jalur reuse berdasarkan kunci
// generator (T22.4): kunci terbukti memakai lookup bertenant;
// kunci yang ditetapkan sebagian (misalnya tenant terisi tetapi
// revisi kosong) tidak pernah jatuh ke bucket legacy bersama;
// kunci nol mempertahankan perilaku lokal legacy.
func (g *Generator) prefixCacheGetLongest(promptIDs []int64) (*KVCache, int, bool) {
	if g.PrefixCacheKey.Proven() {
		return g.PrefixCache.GetLongestWithKey(g.PrefixCacheKey, promptIDs)
	}
	if !g.PrefixCacheKey.IsZero() {
		return nil, 0, false
	}
	return g.PrefixCache.GetLongest(promptIDs)
}

// prefixCachePut adalah pasangan penulisan prefixCacheGetLongest
// dengan aturan fail-safe yang sama.
func (g *Generator) prefixCachePut(promptIDs []int64, cache *KVCache) {
	if g.PrefixCacheKey.Proven() {
		_ = g.PrefixCache.PutWithKey(g.PrefixCacheKey, promptIDs, cache)
		return
	}
	if !g.PrefixCacheKey.IsZero() {
		return
	}
	_ = g.PrefixCache.Put(promptIDs, cache)
}

// forwardTraced menjalankan satu panggilan ForwardFn. Dengan Tracer
// terpasang, panggilan dibungkus span stage yang diberikan dan ForwardFn
// menerima konteks anak; tanpa tracer, panggilan diteruskan persis seperti
// sebelumnya. Hanya durasi dan hasil panggilan forward yang dicatat —
// sampling dan emit di luar span panggilan ini.
func (g *Generator) forwardTraced(ctx context.Context, stage observability.Stage, inputIDs []int64, cache *KVCache) (context.Context, *tensor.Tensor, *KVCache, error) {
	if g.Tracer == nil {
		logits, newCache, err := g.ForwardFn(ctx, inputIDs, cache)
		return ctx, logits, newCache, err
	}
	var span *observability.Span
	ctx, span = g.Tracer.Start(ctx, stage)
	logits, newCache, err := g.ForwardFn(ctx, inputIDs, cache)
	span.End(err)
	return ctx, logits, newCache, err
}

// sliceLastLogits mengekstrak logits posisi terakhir sebagai []float64.
// Logits harus berbentuk [batch..., sequence, vocab] dengan produk dimensi
// batch efektif 1; generasi batch>1 tidak didukung secara eksplisit di
// sini (satu stream sequence per Generator).
func sliceLastLogits(logits *tensor.Tensor) ([]float64, error) {
	if logits == nil {
		return nil, fmt.Errorf("%w: nil logits tensor", errs.ErrInvalidArgument)
	}
	meta, err := logits.Metadata()
	if err != nil {
		return nil, err
	}
	dims := meta.Shape().Dims()
	if len(dims) < 2 {
		return nil, fmt.Errorf("%w: logits harus memiliki setidaknya 2 dimensi", errs.ErrInvalidShape)
	}
	batchProduct := int64(1)
	for _, d := range dims[:len(dims)-2] {
		batchProduct *= d
	}
	if batchProduct != 1 {
		return nil, fmt.Errorf("%w: generation supports a single sequence (batch product %d)", errs.ErrInvalidShape, batchProduct)
	}
	vocabSize := dims[len(dims)-1]
	lastSeqIdx := dims[len(dims)-2] - 1
	if vocabSize <= 0 || lastSeqIdx < 0 {
		return nil, fmt.Errorf("%w: logits shape %v has empty sequence or vocabulary", errs.ErrInvalidShape, dims)
	}
	indices := make([]int64, len(dims))
	indices[len(dims)-2] = lastSeqIdx
	values := make([]float64, int(vocabSize))
	switch meta.DType() {
	case dtype.Float32:
		for i := int64(0); i < vocabSize; i++ {
			indices[len(dims)-1] = i
			v, err := tensor.At[float32](logits, indices...)
			if err != nil {
				return nil, err
			}
			values[i] = float64(v)
		}
	case dtype.Float64:
		for i := int64(0); i < vocabSize; i++ {
			indices[len(dims)-1] = i
			v, err := tensor.At[float64](logits, indices...)
			if err != nil {
				return nil, err
			}
			values[i] = v
		}
	default:
		return nil, fmt.Errorf("%w: logits dtype %v (float32/float64 only)", errs.ErrUnsupportedDType, meta.DType())
	}
	return values, nil
}

// applyRepetitionPenalty menurunkan probabilitas token yang sudah muncul
// pada salinan logits yang dapat dimutasi.
func applyRepetitionPenalty(values []float64, generated []int64, penalty float64) {
	seen := make(map[int64]bool, len(generated))
	for _, id := range generated {
		seen[id] = true
	}
	for id := range seen {
		if id < 0 || id >= int64(len(values)) {
			continue
		}
		if values[id] > 0 {
			values[id] /= penalty
		} else {
			values[id] *= penalty
		}
	}
}
