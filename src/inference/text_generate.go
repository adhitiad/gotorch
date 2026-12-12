package inference

import (
	"context"
	"fmt"
	"strings"
	"sync"

	"github.com/adhitiad/gotorch/src/data"
	"github.com/adhitiad/gotorch/src/errs"
	"github.com/adhitiad/gotorch/src/generation"
	"github.com/adhitiad/gotorch/src/observability"
	"github.com/adhitiad/gotorch/src/tensor"
)

// TextLimits membatasi inference/generation offline.
type TextLimits struct {
	MaxBatchSize    int
	MaxPromptTokens int
	MaxNewTokens    int
	MaxTotalTokens  int
}

func (l TextLimits) withDefaults() TextLimits {
	if l.MaxBatchSize <= 0 {
		l.MaxBatchSize = 1
	}
	if l.MaxPromptTokens <= 0 {
		l.MaxPromptTokens = 2048
	}
	if l.MaxNewTokens <= 0 {
		l.MaxNewTokens = 128
	}
	if l.MaxTotalTokens <= 0 {
		l.MaxTotalTokens = l.MaxPromptTokens + l.MaxNewTokens
	}
	return l
}

func (l TextLimits) Validate() error {
	l = l.withDefaults()
	if l.MaxBatchSize < 1 || l.MaxPromptTokens < 1 || l.MaxNewTokens < 1 || l.MaxTotalTokens < 1 {
		return fmt.Errorf("%w: text limits must be positive", errs.ErrInvalidArgument)
	}
	if l.MaxPromptTokens > l.MaxTotalTokens {
		return fmt.Errorf("%w: MaxPromptTokens exceeds MaxTotalTokens", errs.ErrInvalidArgument)
	}
	return nil
}

// TextRequest adalah permintaan generation/inference teks.
type TextRequest struct {
	Prompt       string
	PromptIDs    []int64
	MaxNewTokens int
}

// TextResult adalah hasil generation teks. Semua slice adalah salinan milik pemanggil.
type TextResult struct {
	PromptTokenIDs []int64
	GeneratedIDs   []int64
	TokenStrings   []string
	Text           string
}

// TextForwardFn adalah fungsi forward autoregressive untuk generation.
type TextForwardFn func(ctx context.Context, inputIDs []int64, cache *generation.KVCache) (*tensor.Tensor, *generation.KVCache, error)

// TextGenerator menggabungkan tokenizer, forward function, dan konfigurasi sampling
// untuk inferensi offline/generation. ForwardFn dan Tokenizer harus aman sesuai kontraknya.
// TextGenerator tidak boleh disalin setelah dipakai; panggilan generation
// diserialisasi karena RNG dan ForwardFn dapat memegang state per-request.
type TextGenerator struct {
	Tokenizer    data.Tokenizer
	ForwardFn    TextForwardFn
	Sampling     generation.SamplingConfig
	Limits       TextLimits
	StopTokenIDs []int64
	StopStrings  []string
	// CachePolicy membatasi KV cache per request. Zero value berarti cache
	// tak terbatas dengan kebijakan reject.
	CachePolicy generation.CachePolicy
	// PrefixCache adalah cache prefix/KV opsional. Hanya aman untuk ForwardFn
	// yang memakai state KV cache; jalur bundle kini inkremental dan
	// mencerminkan state KV transformer ke generation cache sehingga seed
	// prefix direkonstruksi dengan benar (T30.1).
	PrefixCache *generation.PrefixCache
	// PrefixCacheKey adalah identitas semantik reuse untuk PrefixCache di
	// atas. Kunci parsial tidak pernah dipakai; kunci terbukti wajib cocok
	// persis (revisi model, tokenizer, adapter, dtype/kuantisasi,
	// konfigurasi posisi/attention, tenant).
	PrefixCacheKey generation.PrefixCacheKey
	// BlockAllocator, bila diisi, membuat KV cache stream memakai storage
	// blok tensor T30.2. Nil berarti mode legacy tensor kontinu.
	BlockAllocator *generation.KVBlockAllocator
	// PrefillChunkSize membagi prompt menjadi chunk bounded pada prefill
	// (T30.3). Nol berarti prefill sekaligus.
	PrefillChunkSize int
	// Tracer, bila diisi, merekam span tokenize pada Encode prompt dan
	// diteruskan ke generation.Generator untuk span prefill/decode.
	// Nil berarti tanpa span tracing.
	Tracer *observability.Tracer

	mu sync.Mutex
	// cacheLayers, bila positif, disetel loader bundle agar Generator
	// mengalokasikan generation.KVCache sejumlah layer model (mirror dan
	// prefix cache bekerja; lihat NumCacheLayers pada generation.Generator).
	cacheLayers int
}

func (g *TextGenerator) validate() error {
	if g == nil || g.ForwardFn == nil {
		return fmt.Errorf("%w: text generator forward function is required", errs.ErrInvalidArgument)
	}
	if err := g.Limits.withDefaults().Validate(); err != nil {
		return err
	}
	return g.CachePolicy.Validate()
}

// promptIDs mengembalikan konteks hasil (termasuk konteks span tokenize
// bila tracer terpasang) agar span prefill/decode berikutnya tertaut pada
// trace yang sama dengan span tokenize.
func (g *TextGenerator) promptIDs(ctx context.Context, req TextRequest, limits TextLimits) ([]int64, context.Context, error) {
	var ids []int64
	if len(req.PromptIDs) > 0 {
		ids = append([]int64(nil), req.PromptIDs...)
	} else {
		if g.Tokenizer == nil {
			return nil, ctx, fmt.Errorf("%w: tokenizer is required when PromptIDs is empty", errs.ErrInvalidArgument)
		}
		var enc *data.Encoding
		var err error
		if g.Tracer != nil {
			var span *observability.Span
			ctx, span = g.Tracer.Start(ctx, observability.StageTokenize)
			enc, err = g.Tokenizer.Encode(ctx, req.Prompt)
			span.End(err)
		} else {
			enc, err = g.Tokenizer.Encode(ctx, req.Prompt)
		}
		if err != nil {
			return nil, ctx, fmt.Errorf("encode prompt: %w", err)
		}
		ids = append([]int64(nil), enc.IDs()...)
	}
	if len(ids) == 0 {
		return nil, ctx, fmt.Errorf("%w: prompt must not be empty", errs.ErrInvalidArgument)
	}
	if len(ids) > limits.MaxPromptTokens {
		return nil, ctx, fmt.Errorf("%w: prompt tokens %d exceed MaxPromptTokens %d", errs.ErrResourceExhausted, len(ids), limits.MaxPromptTokens)
	}
	if len(ids) > limits.MaxTotalTokens {
		return nil, ctx, fmt.Errorf("%w: prompt tokens %d exceed MaxTotalTokens %d", errs.ErrResourceExhausted, len(ids), limits.MaxTotalTokens)
	}
	return ids, ctx, nil
}

func (g *TextGenerator) maxNewTokens(req TextRequest, limits TextLimits, promptLen int) (int, error) {
	maxNew := req.MaxNewTokens
	if maxNew <= 0 {
		maxNew = limits.MaxNewTokens
	}
	if maxNew > limits.MaxNewTokens {
		return 0, fmt.Errorf("%w: MaxNewTokens %d exceeds limit %d", errs.ErrResourceExhausted, maxNew, limits.MaxNewTokens)
	}
	if promptLen+maxNew > limits.MaxTotalTokens {
		maxNew = limits.MaxTotalTokens - promptLen
	}
	if maxNew < 1 {
		return 0, fmt.Errorf("%w: no room for generation within MaxTotalTokens", errs.ErrResourceExhausted)
	}
	return maxNew, nil
}

// stopStringMatcher mencocokkan stop string terhadap teks
// terakumulasi antar token: potongan token terakhir yang mungkin
// menjadi awalan stop string dipertahankan agar kecocokan lintas
// batas token terdeteksi (regresi D3-4).
type stopStringMatcher struct {
	needle string
	tail   string
}

func (m *stopStringMatcher) matches(token string) bool {
	if m.needle == "" {
		return false
	}
	m.tail += token
	if strings.HasSuffix(m.tail, m.needle) {
		return true
	}
	if excess := len(m.tail) - (len(m.needle) - 1); excess > 0 {
		m.tail = m.tail[excess:]
	}
	return false
}

func (g *TextGenerator) stopCondition(maxNew int) generation.StopCondition {
	stops := make([]generation.StopCondition, 0, 2+len(g.StopStrings))
	stops = append(stops, generation.StopOnMaxTokens(maxNew))
	if len(g.StopTokenIDs) > 0 {
		stops = append(stops, generation.StopOnToken(g.StopTokenIDs...))
	}
	for _, s := range g.StopStrings {
		if s == "" {
			continue
		}
		matcher := &stopStringMatcher{needle: s}
		stops = append(stops, func(_ int64, token string, _ []int64) bool { return matcher.matches(token) })
	}
	return generation.CompositeStopCondition(stops...)
}

// Generate menghasilkan teks untuk satu request.
func (g *TextGenerator) Generate(ctx context.Context, req TextRequest) (*TextResult, error) {
	results, err := g.GenerateBatch(ctx, []TextRequest{req})
	if err != nil {
		return nil, err
	}
	return &results[0], nil
}

// GenerateStream menghasilkan token satu per satu untuk satu request.
// Panggilan diserialisasi pada generator ini.
func (g *TextGenerator) GenerateStream(ctx context.Context, req TextRequest, emit func(generation.GenerationResult) error) (*TextResult, error) {
	if g == nil {
		return nil, fmt.Errorf("%w: text generator is nil", errs.ErrInvalidArgument)
	}
	if ctx == nil {
		return nil, fmt.Errorf("%w: nil context", errs.ErrInvalidArgument)
	}
	g.mu.Lock()
	defer g.mu.Unlock()
	return g.generateStreamLocked(ctx, req, emit)
}

func (g *TextGenerator) generateStreamLocked(ctx context.Context, req TextRequest, emit func(generation.GenerationResult) error) (*TextResult, error) {
	if err := g.validate(); err != nil {
		return nil, err
	}
	limits := g.Limits.withDefaults()
	promptIDs, ctx, err := g.promptIDs(ctx, req, limits)
	if err != nil {
		return nil, err
	}
	maxNew, err := g.maxNewTokens(req, limits, len(promptIDs))
	if err != nil {
		return nil, err
	}
	gen := generation.NewGenerator(g.ForwardFn, g.Sampling)
	gen.NumCacheLayers = g.cacheLayers
	gen.BlockAllocator = g.BlockAllocator
	gen.Tracer = g.Tracer
	gen.MaxNewTokens = maxNew
	gen.CachePolicy = g.CachePolicy
	gen.PrefixCache = g.PrefixCache
	gen.PrefixCacheKey = g.PrefixCacheKey
	gen.PrefillChunkSize = g.PrefillChunkSize
	if g.Tokenizer != nil {
		// Potongan per token hasil Decode satu ID: special token
		// dilewati dan marker continuation dibuang oleh Decode,
		// bukan concatenation mentah Token() (regresi D3-5).
		// Fallback ke Token() bila decode per token gagal (mis.
		// fragmen byte UTF-8 parsial pada tokenizer BPE).
		gen.TokenToString = func(id int64) string {
			if decoded, err := g.Tokenizer.Decode(ctx, []int64{id}); err == nil {
				return decoded
			}
			return g.Tokenizer.Token(id)
		}
	}
	results, err := gen.GenerateStream(ctx, promptIDs, g.stopCondition(maxNew), emit)
	if err != nil {
		return nil, err
	}
	out := &TextResult{PromptTokenIDs: promptIDs, GeneratedIDs: make([]int64, 0, len(results)), TokenStrings: make([]string, 0, len(results))}
	for _, r := range results {
		out.GeneratedIDs = append(out.GeneratedIDs, r.TokenID)
		out.TokenStrings = append(out.TokenStrings, r.Token)
		out.Text += r.Token
	}
	// Text adalah hasil Decode atas seluruh urutan (special token
	// dilewati, marker continuation dibuang), bukan concatenasi
	// potongan mentah (regresi D3-5).
	if g.Tokenizer != nil {
		if decoded, err := g.Tokenizer.Decode(ctx, out.GeneratedIDs); err == nil {
			out.Text = decoded
		}
	}
	return out, nil
}

// GenerateBatch memproses beberapa request secara berurutan dengan batas batch.
// Seluruh batch dijalankan di bawah satu lock agar request tidak saling
// menyisip pada generator yang sama.
func (g *TextGenerator) GenerateBatch(ctx context.Context, requests []TextRequest) ([]TextResult, error) {
	if g == nil {
		return nil, fmt.Errorf("%w: text generator is nil", errs.ErrInvalidArgument)
	}
	if ctx == nil {
		return nil, fmt.Errorf("%w: nil context", errs.ErrInvalidArgument)
	}
	g.mu.Lock()
	defer g.mu.Unlock()
	return g.generateBatchLocked(ctx, requests)
}

func (g *TextGenerator) generateBatchLocked(ctx context.Context, requests []TextRequest) ([]TextResult, error) {
	if err := g.validate(); err != nil {
		return nil, err
	}
	limits := g.Limits.withDefaults()
	if len(requests) == 0 {
		return nil, fmt.Errorf("%w: batch must not be empty", errs.ErrInvalidArgument)
	}
	if len(requests) > limits.MaxBatchSize {
		return nil, fmt.Errorf("%w: batch size %d exceeds MaxBatchSize %d", errs.ErrResourceExhausted, len(requests), limits.MaxBatchSize)
	}
	out := make([]TextResult, 0, len(requests))
	for i, req := range requests {
		if err := ctx.Err(); err != nil {
			return nil, err
		}
		res, err := g.generateStreamLocked(ctx, req, nil)
		if err != nil {
			return nil, fmt.Errorf("request %d: %w", i, err)
		}
		out = append(out, *res)
	}
	return out, nil
}
