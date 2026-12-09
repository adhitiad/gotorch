// Package inference menyediakan runtime model untuk artefak terkuantisasi
// (GGUF dan ONNX terbatas) dalam TASK_14. File ini mengimplementasikan
// T14.6 (Generation and inference integration untuk GGUF): menghubungkan
// model GGUF yang dimuat dengan generation.Generator, implementasi ForwardFn
// yang kompatibel dengan generation.KVCache, prefill/decode separation,
// bounded context, stop conditions, dan streaming token events.
//
// ForwardFn mengabaikan KV cache untuk full-recompute (setiap langkah decode
// menjalankan seluruh history yang telah dihasilkan). Pendekatan ini sederhana
// dan benar untuk model kecil; integrasi KV cache sebenarnya di T14.6 follow-up.
//
// Kode ini Pure Go dan tidak memanggil Python, CGo, atau runtime eksternal
// apa pun.
package inference

import (
	"context"
	"fmt"
	"strings"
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
	model        LoadedModel
	tokenizer    data.Tokenizer
	limits       TextLimits
	sampling     generation.SamplingConfig
	cachePolicy  generation.CachePolicy
	maxNewTokens int
	stopTokenIDs []int64
	stopStrings  []string
	tracer       *observability.Tracer

	// Keadaan history untuk panggilan ForwardFn publik langsung yang
	// di-drive secara manual per cache. Jalur Generate/GenerateStream
	// memakai closure per-stream dan tidak memakai keadaan ini.
	fwdMu      sync.Mutex
	fwdCache   *generation.KVCache
	fwdHistory []int64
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
		model:        model,
		tokenizer:    tokenizer,
		limits:       limits,
		sampling:     opts.Sampling,
		cachePolicy:  opts.CachePolicy,
		maxNewTokens: opts.MaxNewTokens,
		stopTokenIDs: append([]int64(nil), opts.StopTokenIDs...),
		stopStrings:  append([]string(nil), opts.StopStrings...),
		tracer:       opts.Tracer,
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
}

// ForwardFn adalah fungsi forward yang kompatibel dengan generation.Generator
// untuk pemakaian manual langsung. Menerima input token IDs dan KV cache,
// mengembalikan logits dan cache baru. History dipertahankan per identitas
// cache (seperti jalur bundle): panggilan pertama pada cache baru memulai
// history baru, panggilan berikutnya pada cache yang sama melanjutkan
// history. Panggilan langsung bersamaan pada generator yang sama harus
// diserialisasi oleh pemanggil; jalur Generate memakai closure per-stream
// yang aman untuk stream bersamaan yang berbeda.
//
// Implementasi ini melakukan full-recompute: setiap panggilan menjalankan
// seluruh history melalui model. Kebijakan evict-oldest ditolak karena
// posisi absolut token tidak dapat digeser pada forward penuh.
func (g *GGUFGenerator) ForwardFn(ctx context.Context, inputIDs []int64, cache *generation.KVCache) (*tensor.Tensor, *generation.KVCache, error) {
	if ctx == nil {
		return nil, nil, fmt.Errorf("%w: nil context", errs.ErrInvalidArgument)
	}
	if len(inputIDs) == 0 {
		return nil, nil, fmt.Errorf("%w: empty input token ids", errs.ErrInvalidArgument)
	}
	if cache != nil && cache.Policy().Eviction == generation.CacheEvictionOldest {
		return nil, nil, fmt.Errorf("%w: full-recompute forward cannot honor evict-oldest cache policy", errs.ErrUnsupportedOperation)
	}
	g.fwdMu.Lock()
	if cache != g.fwdCache {
		g.fwdCache = cache
		g.fwdHistory = g.fwdHistory[:0]
	}
	g.fwdHistory = append(g.fwdHistory, inputIDs...)
	history := append([]int64(nil), g.fwdHistory...)
	g.fwdMu.Unlock()
	return g.forwardWithHistory(ctx, history)
}

// newForwardFn membuat ForwardFn dengan history milik stream ini saja.
// Aman dipakai oleh beberapa goroutine generation berbeda pada generator
// yang sama karena history tidak dibagi antar-stream.
func (g *GGUFGenerator) newForwardFn() func(ctx context.Context, inputIDs []int64, cache *generation.KVCache) (*tensor.Tensor, *generation.KVCache, error) {
	var history []int64
	return func(ctx context.Context, inputIDs []int64, cache *generation.KVCache) (*tensor.Tensor, *generation.KVCache, error) {
		if cache != nil && cache.Policy().Eviction == generation.CacheEvictionOldest {
			return nil, nil, fmt.Errorf("%w: full-recompute forward cannot honor evict-oldest cache policy", errs.ErrUnsupportedOperation)
		}
		history = append(history, inputIDs...)
		return g.forwardWithHistory(ctx, history)
	}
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

	// Pastikan logits berbentuk [1, seq, vocab] atau [seq, vocab].
	meta, err := tensorLogits.Metadata()
	if err != nil {
		return nil, nil, err
	}
	dims := meta.Shape().Dims()
	if len(dims) == 2 {
		// [seq, vocab] -> tambahkan batch dimensi 1, pertahankan dtype.
		batch := make([]int64, 0, len(dims)+1)
		batch = append(batch, 1)
		batch = append(batch, dims...)
		reshaped, err := tensor.NewTensor(meta.DType(), batch...)
		if err != nil {
			return nil, nil, err
		}
		switch meta.DType() {
		case dtype.Float32:
			values, err := tensor.Read[float32](tensorLogits)
			if err != nil {
				_ = reshaped.Close()
				return nil, nil, err
			}
			if err := tensor.Write(reshaped, values); err != nil {
				_ = reshaped.Close()
				return nil, nil, err
			}
		case dtype.Float64:
			values, err := tensor.Read[float64](tensorLogits)
			if err != nil {
				_ = reshaped.Close()
				return nil, nil, err
			}
			if err := tensor.Write(reshaped, values); err != nil {
				_ = reshaped.Close()
				return nil, nil, err
			}
		default:
			_ = reshaped.Close()
			return nil, nil, fmt.Errorf("%w: 2-D logits dtype %s is not supported for batch normalization", errs.ErrUnsupportedDType, meta.DType())
		}
		_ = tensorLogits.Close()
		tensorLogits = reshaped
		dims = batch
	}
	if len(dims) != 3 {
		return nil, nil, fmt.Errorf("%w: logits harus berbentuk [batch, seq, vocab], dapat %d dimensi", errs.ErrInvalidShape, len(dims))
	}
	if dims[0] != 1 {
		return nil, nil, fmt.Errorf("%w: generation mendukung batch efektif 1, dapat batch %d", errs.ErrInvalidShape, dims[0])
	}

	return tensorLogits, nil, nil
}

// Generate menghasilkan teks untuk satu prompt.
func (g *GGUFGenerator) Generate(ctx context.Context, prompt string) (*TextResult, error) {
	if ctx == nil {
		return nil, fmt.Errorf("%w: nil context", errs.ErrInvalidArgument)
	}
	if g.tokenizer == nil {
		return nil, fmt.Errorf("%w: tokenizer is required for text prompt generation", errs.ErrInvalidArgument)
	}
	var enc *data.Encoding
	var err error
	if g.tracer != nil {
		var span *observability.Span
		ctx, span = g.tracer.Start(ctx, observability.StageTokenize)
		enc, err = g.tokenizer.Encode(ctx, prompt)
		span.End(err)
	} else {
		enc, err = g.tokenizer.Encode(ctx, prompt)
	}
	if err != nil {
		return nil, fmt.Errorf("encode prompt: %w", err)
	}
	promptIDs := enc.IDs()
	return g.GenerateIDs(ctx, promptIDs)
}

// GenerateIDs menghasilkan teks dari daftar ID token prompt.
func (g *GGUFGenerator) GenerateIDs(ctx context.Context, promptIDs []int64) (*TextResult, error) {
	if ctx == nil {
		return nil, fmt.Errorf("%w: nil context", errs.ErrInvalidArgument)
	}
	if len(promptIDs) == 0 {
		return nil, fmt.Errorf("%w: prompt must not be empty", errs.ErrInvalidArgument)
	}
	if err := g.sampling.Validate(); err != nil {
		return nil, err
	}
	if err := g.cachePolicy.Validate(); err != nil {
		return nil, err
	}

	limits := g.limits.withDefaults()
	if len(promptIDs) > limits.MaxPromptTokens {
		return nil, fmt.Errorf("%w: prompt tokens %d exceed MaxPromptTokens %d", errs.ErrResourceExhausted, len(promptIDs), limits.MaxPromptTokens)
	}
	if len(promptIDs) > limits.MaxTotalTokens {
		return nil, fmt.Errorf("%w: prompt tokens %d exceed MaxTotalTokens %d", errs.ErrResourceExhausted, len(promptIDs), limits.MaxTotalTokens)
	}

	maxNew := g.maxNewTokens
	if maxNew <= 0 {
		maxNew = limits.MaxNewTokens
	}
	if maxNew > limits.MaxNewTokens {
		return nil, fmt.Errorf("%w: MaxNewTokens %d exceeds limit %d", errs.ErrResourceExhausted, maxNew, limits.MaxNewTokens)
	}
	if len(promptIDs)+maxNew > limits.MaxTotalTokens {
		maxNew = limits.MaxTotalTokens - len(promptIDs)
	}
	if maxNew < 1 {
		return nil, fmt.Errorf("%w: no room for generation within MaxTotalTokens", errs.ErrResourceExhausted)
	}
	if limit := g.effectiveContextLimit(); limit > 0 && int64(len(promptIDs))+int64(maxNew) > limit {
		return nil, fmt.Errorf("%w: prompt tokens %d plus %d new tokens exceed model context limit %d", errs.ErrResourceExhausted, len(promptIDs), maxNew, limit)
	}

	gen := generation.NewGenerator(g.newForwardFn(), g.sampling)
	gen.Tracer = g.tracer
	gen.MaxNewTokens = maxNew
	gen.CachePolicy = g.cachePolicy
	if g.tokenizer != nil {
		gen.TokenToString = func(id int64) string { return g.tokenizer.Token(id) }
	}

	stop := g.buildStopCondition(maxNew)
	results, err := gen.GenerateStream(ctx, promptIDs, stop, nil)
	if err != nil {
		return nil, fmt.Errorf("generation: %w", err)
	}

	generatedIDs := make([]int64, 0, len(results))
	tokenStrings := make([]string, 0, len(results))
	for _, r := range results {
		generatedIDs = append(generatedIDs, r.TokenID)
		tokenStrings = append(tokenStrings, r.Token)
	}

	return &TextResult{
		PromptTokenIDs: promptIDs,
		GeneratedIDs:   generatedIDs,
		TokenStrings:   tokenStrings,
		Text:           strings.Join(tokenStrings, ""),
	}, nil
}

// buildStopCondition membangun stop condition gabungan.
func (g *GGUFGenerator) buildStopCondition(maxNew int) generation.StopCondition {
	stops := make([]generation.StopCondition, 0, 2+len(g.stopStrings))
	stops = append(stops, generation.StopOnMaxTokens(maxNew))
	if len(g.stopTokenIDs) > 0 {
		stops = append(stops, generation.StopOnToken(g.stopTokenIDs...))
	}
	for _, s := range g.stopStrings {
		stopStr := s
		stops = append(stops, func(_ int64, token string, _ []int64) bool { return token == stopStr })
	}
	return generation.CompositeStopCondition(stops...)
}

// GenerateStream menghasilkan token secara streaming (sinkron pada goroutine
// pemanggil). Emit dipanggil untuk setiap token yang dihasilkan.
func (g *GGUFGenerator) GenerateStream(ctx context.Context, prompt string, emit func(generation.GenerationResult) error) ([]*generation.GenerationResult, error) {
	if ctx == nil {
		return nil, fmt.Errorf("%w: nil context", errs.ErrInvalidArgument)
	}
	if g.tokenizer == nil {
		return nil, fmt.Errorf("%w: tokenizer is required for text prompt generation", errs.ErrInvalidArgument)
	}
	var enc *data.Encoding
	var err error
	if g.tracer != nil {
		var span *observability.Span
		ctx, span = g.tracer.Start(ctx, observability.StageTokenize)
		enc, err = g.tokenizer.Encode(ctx, prompt)
		span.End(err)
	} else {
		enc, err = g.tokenizer.Encode(ctx, prompt)
	}
	if err != nil {
		return nil, fmt.Errorf("encode prompt: %w", err)
	}
	return g.GenerateStreamIDs(ctx, enc.IDs(), emit)
}

// GenerateStreamIDs menghasilkan token secara streaming dari daftar ID token.
func (g *GGUFGenerator) GenerateStreamIDs(ctx context.Context, promptIDs []int64, emit func(generation.GenerationResult) error) ([]*generation.GenerationResult, error) {
	if ctx == nil {
		return nil, fmt.Errorf("%w: nil context", errs.ErrInvalidArgument)
	}
	if len(promptIDs) == 0 {
		return nil, fmt.Errorf("%w: prompt must not be empty", errs.ErrInvalidArgument)
	}
	if err := g.sampling.Validate(); err != nil {
		return nil, err
	}
	if err := g.cachePolicy.Validate(); err != nil {
		return nil, err
	}

	limits := g.limits.withDefaults()
	if len(promptIDs) > limits.MaxPromptTokens {
		return nil, fmt.Errorf("%w: prompt tokens %d exceed MaxPromptTokens %d", errs.ErrResourceExhausted, len(promptIDs), limits.MaxPromptTokens)
	}
	if len(promptIDs) > limits.MaxTotalTokens {
		return nil, fmt.Errorf("%w: prompt tokens %d exceed MaxTotalTokens %d", errs.ErrResourceExhausted, len(promptIDs), limits.MaxTotalTokens)
	}

	maxNew := g.maxNewTokens
	if maxNew <= 0 {
		maxNew = limits.MaxNewTokens
	}
	if maxNew > limits.MaxNewTokens {
		return nil, fmt.Errorf("%w: MaxNewTokens %d exceeds limit %d", errs.ErrResourceExhausted, maxNew, limits.MaxNewTokens)
	}
	if len(promptIDs)+maxNew > limits.MaxTotalTokens {
		maxNew = limits.MaxTotalTokens - len(promptIDs)
	}
	if maxNew < 1 {
		return nil, fmt.Errorf("%w: no room for generation within MaxTotalTokens", errs.ErrResourceExhausted)
	}
	if limit := g.effectiveContextLimit(); limit > 0 && int64(len(promptIDs))+int64(maxNew) > limit {
		return nil, fmt.Errorf("%w: prompt tokens %d plus %d new tokens exceed model context limit %d", errs.ErrResourceExhausted, len(promptIDs), maxNew, limit)
	}

	gen := generation.NewGenerator(g.newForwardFn(), g.sampling)
	gen.Tracer = g.tracer
	gen.MaxNewTokens = maxNew
	gen.CachePolicy = g.cachePolicy
	if g.tokenizer != nil {
		gen.TokenToString = func(id int64) string { return g.tokenizer.Token(id) }
	}

	stop := g.buildStopCondition(maxNew)
	results := make([]*generation.GenerationResult, 0)
	cb := func(r generation.GenerationResult) error {
		copy := r
		results = append(results, &copy)
		if emit != nil {
			if err := emit(r); err != nil {
				return fmt.Errorf("emit token: %w", err)
			}
		}
		return nil
	}
	if _, err := gen.GenerateStream(ctx, promptIDs, stop, cb); err != nil {
		return nil, fmt.Errorf("generation: %w", err)
	}
	return results, nil
}
