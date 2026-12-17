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
	state, err := newStepState(g, ctx, promptIDs, stop, emit)
	if err != nil {
		return nil, err
	}
	// Tutup cache yang aktif saat GenerateStream kembali; ForwardFn boleh
	// mengganti cache, dan cache pengganti tetap menjadi milik generator.
	defer func() { _ = state.Close() }()
	for {
		done, err := state.Step()
		if err != nil {
			return nil, err
		}
		if done {
			break
		}
	}
	return state.Results(), nil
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
