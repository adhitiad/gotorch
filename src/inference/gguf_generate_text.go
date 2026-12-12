package inference

// File ini berisi API generation teks dan streaming GGUFGenerator
// (Generate, GenerateIDs, GenerateStream, GenerateStreamIDs) yang
// dibangun di atas ForwardFn inkremental pada gguf_generate.go.

import (
	"context"
	"fmt"
	"strings"

	"github.com/adhitiad/gotorch/src/data"
	"github.com/adhitiad/gotorch/src/errs"
	"github.com/adhitiad/gotorch/src/generation"
	"github.com/adhitiad/gotorch/src/observability"
)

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

	forwardFn, cleanup := g.newForwardFn()
	defer cleanup()
	gen := generation.NewGenerator(forwardFn, g.sampling)
	gen.NumCacheLayers = g.cacheLayers()
	gen.BlockAllocator = g.blockAlloc
	gen.PrefixCache = g.prefixCache
	gen.PrefixCacheKey = g.prefixCacheKey
	gen.PrefillChunkSize = g.prefillChunkSize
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

	text := strings.Join(tokenStrings, "")
	if _, isGGUF := g.tokenizer.(*ggufTokenizer); isGGUF {
		// Token BPE per-token masih memakai penanda byte-level (mis. Ġ);
		// Decode atas seluruh urutan menghasilkan teks yang benar
		// termasuk penggabungan byte UTF-8 lintas token.
		if decoded, err := g.tokenizer.Decode(ctx, generatedIDs); err == nil {
			text = decoded
		}
	}
	return &TextResult{
		PromptTokenIDs: append([]int64(nil), promptIDs...),
		GeneratedIDs:   generatedIDs,
		TokenStrings:   tokenStrings,
		Text:           text,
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
		if s == "" {
			continue
		}
		matcher := &stopStringMatcher{needle: s}
		stops = append(stops, func(_ int64, token string, _ []int64) bool { return matcher.matches(token) })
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

	forwardFn, cleanup := g.newForwardFn()
	defer cleanup()
	gen := generation.NewGenerator(forwardFn, g.sampling)
	gen.NumCacheLayers = g.cacheLayers()
	gen.BlockAllocator = g.blockAlloc
	gen.PrefixCache = g.prefixCache
	gen.PrefixCacheKey = g.prefixCacheKey
	gen.PrefillChunkSize = g.prefillChunkSize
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
