// Package inference menyediakan runtime model untuk artefak terkuantisasi
// (GGUF dan ONNX terbatas) dalam TASK_14. File ini mengimplementasikan
// T14.6 (Generation and inference integration untuk GGUF) dan T30.1
// (incremental generation): menghubungkan model GGUF yang dimuat dengan
// generation.Generator, prefill/decode separation, bounded context, stop
// conditions, dan streaming token events.
//
// ForwardFn berjalan inkremental bila model mengimplementasikan
// kvStateModel (semua model hasil GGUFModelLoader): state KV transformer
// per stream hanya mengonsumsi token baru, dan generation.KVCache milik
// Generator dicerminkan dari state yang sama (termasuk rekonstruksi dari
// cache yang ter-seed prefix). Model LoadedModel lain tanpa kemampuan itu
// memakai jalur full-recompute lama secara eksplisit (hasil identik,
// biaya tumbuh terhadap panjang sequence).
//
// Kode ini Pure Go dan tidak memanggil Python, CGo, atau runtime eksternal
// apa pun.
package inference

import (
	"context"
	"fmt"
	"sync"

	"github.com/adhitiad/gotorch/src/data"
	"github.com/adhitiad/gotorch/src/dtype"
	"github.com/adhitiad/gotorch/src/errs"
	"github.com/adhitiad/gotorch/src/generation"
	"github.com/adhitiad/gotorch/src/observability"
	"github.com/adhitiad/gotorch/src/tensor"
)

// GGUFGenerator adalah generator teks yang terikat pada model GGUF yang
// dimuat. Ia menyediakan ForwardFn yang kompatibel dengan generation.Generator
// dan menangani tokenisasi, stop condition, dan bounded context.
type GGUFGenerator struct {
	model            LoadedModel
	tokenizer        data.Tokenizer
	limits           TextLimits
	sampling         generation.SamplingConfig
	cachePolicy      generation.CachePolicy
	maxNewTokens     int
	stopTokenIDs     []int64
	stopStrings      []string
	tracer           *observability.Tracer
	blockAlloc       *generation.KVBlockAllocator
	prefixCache      *generation.PrefixCache
	prefixCacheKey   generation.PrefixCacheKey
	prefillChunkSize int

	// Keadaan stream untuk panggilan ForwardFn publik langsung yang
	// di-drive secara manual per cache. Jalur Generate/GenerateStream
	// memakai closure per-stream dan tidak memakai keadaan ini.
	fwdMu     sync.Mutex
	fwdCache  *generation.KVCache
	fwdStream *ggufStreamState
}

// NewGGUFGenerator membuat generator teks untuk model GGUF. Model harus
// non-nil dan memiliki tokenizer yang terikat (non-nil) untuk encoding
// prompt teks. Tokenizer opsional jika selalu menggunakan PromptIDs.
func NewGGUFGenerator(model LoadedModel, tokenizer data.Tokenizer, opts GGUFGeneratorOptions) (*GGUFGenerator, error) {
	if model == nil {
		return nil, fmt.Errorf("%w: loaded model is required", errs.ErrInvalidArgument)
	}
	limits := opts.Limits.withDefaults()
	if tokenizer == nil && opts.RequireTokenizer {
		return nil, fmt.Errorf("%w: tokenizer is required for GGUF generator", errs.ErrInvalidArgument)
	}
	return &GGUFGenerator{
		model:            model,
		tokenizer:        tokenizer,
		limits:           limits,
		sampling:         opts.Sampling,
		cachePolicy:      opts.CachePolicy,
		maxNewTokens:     opts.MaxNewTokens,
		stopTokenIDs:     append([]int64(nil), opts.StopTokenIDs...),
		stopStrings:      append([]string(nil), opts.StopStrings...),
		tracer:           opts.Tracer,
		blockAlloc:       opts.BlockAllocator,
		prefixCache:      opts.PrefixCache,
		prefixCacheKey:   opts.PrefixCacheKey,
		prefillChunkSize: opts.PrefillChunkSize,
	}, nil
}

// GGUFGeneratorOptions mengontrol konstruksi GGUFGenerator.
type GGUFGeneratorOptions struct {
	// Limits membatasi batch, prompt, dan token baru.
	Limits TextLimits
	// Sampling mengonfigurasi strategi sampling.
	Sampling generation.SamplingConfig
	// CachePolicy membatasi KV cache per generation.
	CachePolicy generation.CachePolicy
	// MaxNewTokens adalah batas default token baru; 0 berarti ikut Limits.
	MaxNewTokens int
	// StopTokenIDs adalah daftar ID token yang menghentikan generation.
	StopTokenIDs []int64
	// StopStrings adalah daftar string yang menghentikan generation.
	StopStrings []string
	// RequireTokenizer bila true menolak konstruksi bila tokenizer nil.
	RequireTokenizer bool
	// Tracer, bila diisi, merekam span tokenize pada Encode prompt dan
	// diteruskan ke generation.Generator untuk span prefill/decode.
	Tracer *observability.Tracer
	// BlockAllocator, bila diisi, membuat KV cache stream memakai storage
	// blok tensor T30.2 dari allocator bersama (bound MaxBlocks/budget
	// ditegakkan sebelum alokasi; mirror menulis delta saja). Nil berarti
	// mode legacy tensor kontinu.
	BlockAllocator *generation.KVBlockAllocator
	// PrefixCache, bila diisi, mengaktifkan reuse prefix antar-request pada
	// jalur Generate. Hanya aman bersama model inkremental (state dicerminkan
	// ke cache); PrefixCacheKey wajib membuktikan identitas semantik bila
	// cache dikonfigurasi RequireSemanticKey.
	PrefixCache *generation.PrefixCache
	// PrefixCacheKey adalah identitas semantik untuk PrefixCache di atas
	// (model revision, tokenizer, adapter, konfigurasi posisi/attention,
	// tenant). Kunci parsial tidak pernah dipakai untuk reuse.
	PrefixCacheKey generation.PrefixCacheKey
	// PrefillChunkSize membagi prompt menjadi chunk bounded pada prefill
	// (T30.3, diteruskan ke generation.Generator). Nol berarti prefill
	// sekaligus. Hanya bermanfaat untuk model inkremental; nilai negatif
	// ditolak saat generation dimulai.
	PrefillChunkSize int
}

// ForwardFn adalah fungsi forward yang kompatibel dengan generation.Generator
// untuk pemakaian manual langsung. Menerima input token IDs dan KV cache,
// mengembalikan logits dan cache yang sama. State stream dipertahankan per
// identitas cache: panggilan pertama pada cache baru memulai state baru
// (direkonstruksi dari cache ter-seed bila ada), panggilan berikutnya pada
// cache yang sama melanjutkan posisi absolut. Panggilan langsung bersamaan
// pada generator yang sama diserialisasi lewat mutex internal; jalur
// Generate memakai closure per-stream yang terpisah antar stream.
//
// Kebijakan evict-oldest ditolak: posisi absolut token yang sudah ter-cache
// tidak boleh bergeser (lihat kontrak T30.1 di audit TASK_30_AUDIT_T30.0).
func (g *GGUFGenerator) ForwardFn(ctx context.Context, inputIDs []int64, cache *generation.KVCache) (*tensor.Tensor, *generation.KVCache, error) {
	if ctx == nil {
		return nil, nil, fmt.Errorf("%w: nil context", errs.ErrInvalidArgument)
	}
	if len(inputIDs) == 0 {
		return nil, nil, fmt.Errorf("%w: empty input token ids", errs.ErrInvalidArgument)
	}
	if cache != nil && cache.Policy().Eviction == generation.CacheEvictionOldest {
		return nil, nil, fmt.Errorf("%w: incremental forward cannot honor evict-oldest cache policy", errs.ErrUnsupportedOperation)
	}
	g.fwdMu.Lock()
	defer g.fwdMu.Unlock()
	if cache != g.fwdCache {
		g.fwdStream.close()
		g.fwdStream = nil
		g.fwdCache = cache
	}
	if g.fwdStream == nil {
		stream, err := g.newStreamState(cache)
		if err != nil {
			return nil, nil, err
		}
		g.fwdStream = stream
	}
	return g.stepStream(ctx, g.fwdStream, inputIDs, cache)
}

// newForwardFn membuat ForwardFn dengan state milik stream ini saja
// beserta cleanup yang melepas state tersebut (wajib dipanggil pemanggil
// setelah generation selesai; tensor tidak memiliki finalizer).
// Aman dipakai oleh beberapa goroutine generation berbeda pada generator
// yang sama karena state tidak dibagi antar-stream.
func (g *GGUFGenerator) newForwardFn() (func(ctx context.Context, inputIDs []int64, cache *generation.KVCache) (*tensor.Tensor, *generation.KVCache, error), func()) {
	var stream *ggufStreamState
	cleanup := func() {
		stream.close()
		stream = nil
	}
	fn := func(ctx context.Context, inputIDs []int64, cache *generation.KVCache) (*tensor.Tensor, *generation.KVCache, error) {
		if ctx == nil {
			return nil, nil, fmt.Errorf("%w: nil context", errs.ErrInvalidArgument)
		}
		if len(inputIDs) == 0 {
			return nil, nil, fmt.Errorf("%w: empty input token ids", errs.ErrInvalidArgument)
		}
		if cache != nil && cache.Policy().Eviction == generation.CacheEvictionOldest {
			return nil, nil, fmt.Errorf("%w: incremental forward cannot honor evict-oldest cache policy", errs.ErrUnsupportedOperation)
		}
		if stream == nil {
			created, err := g.newStreamState(cache)
			if err != nil {
				return nil, nil, err
			}
			stream = created
		}
		return g.stepStream(ctx, stream, inputIDs, cache)
	}
	return fn, cleanup
}

// Close melepas state stream manual yang dipegang ForwardFn. Model tidak
// ditutup (kepemilikannya tetap di pemanggil). Setelah Close, panggilan
// ForwardFn manual berikutnya memulai stream baru.
func (g *GGUFGenerator) Close() error {
	if g == nil {
		return nil
	}
	g.fwdMu.Lock()
	defer g.fwdMu.Unlock()
	g.fwdStream.close()
	g.fwdStream = nil
	g.fwdCache = nil
	return nil
}

// effectiveContextLimit mengembalikan batas konteks model efektif (0 bila
// deskriptor tidak menyatakan batas).
func (g *GGUFGenerator) effectiveContextLimit() int64 {
	if g == nil || g.model == nil {
		return 0
	}
	return descContextLimit(g.model.Descriptor())
}

// forwardWithHistory menjalankan model pada seluruh history token dan
// menormalkan logits ke bentuk [1, seq, vocab].
func (g *GGUFGenerator) forwardWithHistory(ctx context.Context, history []int64) (*tensor.Tensor, *generation.KVCache, error) {
	if ctx == nil {
		return nil, nil, fmt.Errorf("%w: nil context", errs.ErrInvalidArgument)
	}
	if len(history) == 0 {
		return nil, nil, fmt.Errorf("%w: empty token history", errs.ErrInvalidArgument)
	}
	if g.model == nil {
		return nil, nil, fmt.Errorf("%w: model is not initialized", errs.ErrInvalidState)
	}
	if err := ctx.Err(); err != nil {
		return nil, nil, err
	}

	// Jalankan model melalui LoadedModel.Forward.
	logits, _, err := g.model.Forward(ctx, history, nil)
	if err != nil {
		return nil, nil, fmt.Errorf("model forward: %w", err)
	}

	tensorLogits, ok := logits.(*tensor.Tensor)
	if !ok {
		return nil, nil, fmt.Errorf("%w: model forward returned non-tensor output", errs.ErrInvalidState)
	}
	normalized, err := normalizeGenerationLogits(tensorLogits)
	if err != nil {
		return nil, nil, err
	}
	return normalized, nil, nil
}

// normalizeGenerationLogits menormalkan logits ke [1, seq, vocab]. Ia
// mengambil alih kepemilikan tensor input (menutupnya bila membentuk ulang)
// dan mengembalikan tensor milik pemanggil.
func normalizeGenerationLogits(tensorLogits *tensor.Tensor) (*tensor.Tensor, error) {
	meta, err := tensorLogits.Metadata()
	if err != nil {
		_ = tensorLogits.Close()
		return nil, err
	}
	dims := meta.Shape().Dims()
	if len(dims) == 2 {
		// [seq, vocab] -> tambahkan batch dimensi 1, pertahankan dtype.
		batch := make([]int64, 0, len(dims)+1)
		batch = append(batch, 1)
		batch = append(batch, dims...)
		reshaped, err := tensor.NewTensor(meta.DType(), batch...)
		if err != nil {
			_ = tensorLogits.Close()
			return nil, err
		}
		switch meta.DType() {
		case dtype.Float32:
			values, err := tensor.Read[float32](tensorLogits)
			if err != nil {
				_ = reshaped.Close()
				_ = tensorLogits.Close()
				return nil, err
			}
			if err := tensor.Write(reshaped, values); err != nil {
				_ = reshaped.Close()
				_ = tensorLogits.Close()
				return nil, err
			}
		case dtype.Float64:
			values, err := tensor.Read[float64](tensorLogits)
			if err != nil {
				_ = reshaped.Close()
				_ = tensorLogits.Close()
				return nil, err
			}
			if err := tensor.Write(reshaped, values); err != nil {
				_ = reshaped.Close()
				_ = tensorLogits.Close()
				return nil, err
			}
		default:
			_ = reshaped.Close()
			_ = tensorLogits.Close()
			return nil, fmt.Errorf("%w: 2-D logits dtype %s is not supported for batch normalization", errs.ErrUnsupportedDType, meta.DType())
		}
		_ = tensorLogits.Close()
		tensorLogits = reshaped
		dims = batch
	}
	if len(dims) != 3 {
		_ = tensorLogits.Close()
		return nil, fmt.Errorf("%w: logits harus berbentuk [batch, seq, vocab], dapat %d dimensi", errs.ErrInvalidShape, len(dims))
	}
	if dims[0] != 1 {
		_ = tensorLogits.Close()
		return nil, fmt.Errorf("%w: generation mendukung batch efektif 1, dapat batch %d", errs.ErrInvalidShape, dims[0])
	}
	return tensorLogits, nil
}
