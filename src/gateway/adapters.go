package gateway

import (
	"context"
	"fmt"
	"math"

	"github.com/adhitiad/gotorch/src/errs"
	"github.com/adhitiad/gotorch/src/generation"
	"github.com/adhitiad/gotorch/src/inference"
	"github.com/adhitiad/gotorch/src/rag"
)

// textGeneratorChat menyesuaikan inference.TextGenerator. TextGenerator
// menserialisasi panggilan per generator (mutex internal), jadi stream
// konkuren ke model yang sama mengantre di backend; penjadwalan penuh
// adalah T17.3.
type textGeneratorChat struct{ g *inference.TextGenerator }

func (a textGeneratorChat) Generate(ctx context.Context, prompt string, maxTokens int) (string, Usage, error) {
	res, err := a.g.Generate(ctx, inference.TextRequest{Prompt: prompt, MaxNewTokens: maxTokens})
	if err != nil {
		return "", Usage{}, err
	}
	return res.Text, Usage{PromptTokens: len(res.PromptTokenIDs), CompletionTokens: len(res.GeneratedIDs)}, nil
}

func (a textGeneratorChat) GenerateStream(ctx context.Context, prompt string, maxTokens int, emit func(delta string) error) (Usage, error) {
	res, err := a.g.GenerateStream(ctx, inference.TextRequest{Prompt: prompt, MaxNewTokens: maxTokens},
		func(r generation.GenerationResult) error { return emit(r.Token) })
	if err != nil {
		return Usage{}, err
	}
	return Usage{PromptTokens: len(res.PromptTokenIDs), CompletionTokens: len(res.GeneratedIDs)}, nil
}

// TextGeneratorBackend membuat ChatBackend dari inference.TextGenerator.
func TextGeneratorBackend(g *inference.TextGenerator) (ChatBackend, error) {
	if g == nil {
		return nil, fmt.Errorf("%w: text generator is nil", errs.ErrInvalidArgument)
	}
	return textGeneratorChat{g: g}, nil
}

// ggufChat menyesuaikan inference.GGUFGenerator. Per-request max_tokens
// gateway tidak dapat diteruskan karena API generator GGUF membatasi
// token baru dari konfigurasi konstruksi (GGUFGeneratorOptions.MaxNewTokens
// / TextLimits); cap konstruksi itulah yang efektif dan tidak pernah
// dilampaui. Request yang meminta lebih banyak tetap dibatasi cap server,
// tetapi generation dapat berhenti lebih awal mengikuti cap generator.
type ggufChat struct{ g *inference.GGUFGenerator }

func (a ggufChat) Generate(ctx context.Context, prompt string, _ int) (string, Usage, error) {
	res, err := a.g.Generate(ctx, prompt)
	if err != nil {
		return "", Usage{}, err
	}
	return res.Text, Usage{PromptTokens: len(res.PromptTokenIDs), CompletionTokens: len(res.GeneratedIDs)}, nil
}

func (a ggufChat) GenerateStream(ctx context.Context, prompt string, _ int, emit func(delta string) error) (Usage, error) {
	res, err := a.g.GenerateStream(ctx, prompt, func(r generation.GenerationResult) error { return emit(r.Token) })
	if err != nil {
		return Usage{}, err
	}
	// GGUFGenerator.GenerateStream tidak melaporkan prompt tokens;
	// completion dihitung dari hasil, prompt dilaporkan 0 (tidak dilaporkan).
	return Usage{CompletionTokens: len(res)}, nil
}

// GGUFBackend membuat ChatBackend dari inference.GGUFGenerator.
func GGUFBackend(g *inference.GGUFGenerator) (ChatBackend, error) {
	if g == nil {
		return nil, fmt.Errorf("%w: gguf generator is nil", errs.ErrInvalidArgument)
	}
	return ggufChat{g: g}, nil
}

// FuncChatBackend menyesuaikan fungsi aplikasi menjadi ChatBackend.
// GenerateFn wajib diisi. Bila StreamFn nil, stream memanggil GenerateFn
// sekali lalu meng-emit teks utuh sebagai satu delta.
type FuncChatBackend struct {
	GenerateFn func(ctx context.Context, prompt string, maxTokens int) (string, Usage, error)
	StreamFn   func(ctx context.Context, prompt string, maxTokens int, emit func(delta string) error) (Usage, error)
}

func (b FuncChatBackend) validate() error {
	if b.GenerateFn == nil {
		return fmt.Errorf("%w: chat generate function is nil", errs.ErrInvalidArgument)
	}
	return nil
}

// Generate menjalankan GenerateFn yang dibungkus.
func (b FuncChatBackend) Generate(ctx context.Context, prompt string, maxTokens int) (string, Usage, error) {
	if err := b.validate(); err != nil {
		return "", Usage{}, err
	}
	return b.GenerateFn(ctx, prompt, maxTokens)
}

// GenerateStream menjalankan StreamFn, atau fallback satu delta utuh.
func (b FuncChatBackend) GenerateStream(ctx context.Context, prompt string, maxTokens int, emit func(delta string) error) (Usage, error) {
	if b.StreamFn != nil {
		return b.StreamFn(ctx, prompt, maxTokens, emit)
	}
	text, usage, err := b.Generate(ctx, prompt, maxTokens)
	if err != nil {
		return Usage{}, err
	}
	if text != "" {
		if err := emit(text); err != nil {
			return Usage{}, err
		}
	}
	return usage, nil
}

// ragEmbedder menyesuaikan rag.Embedder (termasuk adapter model lokal
// aplikasi lewat rag.FuncEmbedder) menjadi EmbedBackend.
type ragEmbedder struct{ e rag.Embedder }

func (a ragEmbedder) Embed(ctx context.Context, inputs []string) ([][]float64, error) {
	vectors, err := a.e.Embed(ctx, inputs)
	if err != nil {
		return nil, err
	}
	out := make([][]float64, len(vectors))
	for i, vec := range vectors {
		row := make([]float64, len(vec))
		for j, v := range vec {
			f := float64(v)
			if math.IsNaN(f) || math.IsInf(f, 0) {
				return nil, fmt.Errorf("%w: embedding %d contains non-finite value", errs.ErrInternal, i)
			}
			row[j] = f
		}
		out[i] = row
	}
	return out, nil
}

// RagEmbedderBackend membuat EmbedBackend dari rag.Embedder.
func RagEmbedderBackend(e rag.Embedder) (EmbedBackend, error) {
	if e == nil {
		return nil, fmt.Errorf("%w: embedder is nil", errs.ErrInvalidArgument)
	}
	if err := e.Metadata().Validate(); err != nil {
		return nil, err
	}
	return ragEmbedder{e: e}, nil
}

// FuncEmbedBackend menyesuaikan fungsi aplikasi menjadi EmbedBackend.
type FuncEmbedBackend struct {
	Fn func(ctx context.Context, inputs []string) ([][]float64, error)
}

// Embed menjalankan fungsi yang dibungkus.
func (b FuncEmbedBackend) Embed(ctx context.Context, inputs []string) ([][]float64, error) {
	if b.Fn == nil {
		return nil, fmt.Errorf("%w: embed function is nil", errs.ErrInvalidArgument)
	}
	return b.Fn(ctx, inputs)
}
