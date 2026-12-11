package gateway

import (
	"context"
	"testing"

	"github.com/adhitiad/gotorch/src/data"
	"github.com/adhitiad/gotorch/src/dtype"
	"github.com/adhitiad/gotorch/src/generation"
	"github.com/adhitiad/gotorch/src/inference"
	"github.com/adhitiad/gotorch/src/rag"
	"github.com/adhitiad/gotorch/src/tensor"
)

// TestTextGeneratorAdapter membuktikan adapter backend nyata
// (inference.TextGenerator dengan forward+tokenizer fixture) bekerja
// lewat interface gateway untuk generate dan stream.
func TestTextGeneratorAdapter(t *testing.T) {
	tok, err := data.NewTokenizerFunc(
		func(_ context.Context, text string) (*data.Encoding, error) {
			ids := make([]int64, 0, len(text))
			tokens := make([]string, 0, len(text))
			offsets := make([][2]int64, 0, len(text))
			special := make([]bool, 0, len(text))
			for i, r := range text {
				ids = append(ids, int64(r%8))
				tokens = append(tokens, string(r))
				offsets = append(offsets, [2]int64{int64(i), int64(i + 1)})
				special = append(special, false)
			}
			return data.NewEncoding(ids, tokens, offsets, special)
		},
		func(_ context.Context, ids []int64) (string, error) {
			b := make([]byte, 0, len(ids))
			for _, id := range ids {
				b = append(b, byte('a'+rune(id%8)))
			}
			return string(b), nil
		}, 8, nil)
	if err != nil {
		t.Fatal(err)
	}
	forward := func(_ context.Context, inputIDs []int64, _ *generation.KVCache) (*tensor.Tensor, *generation.KVCache, error) {
		vocab := 8
		next := (int(inputIDs[len(inputIDs)-1]) + 1) % vocab
		logits := make([]float32, vocab)
		logits[next] = 10
		tensor76, err := tensor.NewTensor(dtype.Float32, 1, 1, int64(vocab))
		if err != nil {
			return nil, nil, err
		}
		if err := tensor.Write(tensor76, logits); err != nil {
			_ = tensor76.Close()
			return nil, nil, err
		}
		return tensor76, nil, nil
	}
	gen := &inference.TextGenerator{
		Tokenizer: tok, ForwardFn: forward,
		Sampling: generation.SamplingConfig{Temperature: 0, RepetitionPenalty: 1, Seed: 42},
		Limits:   inference.TextLimits{MaxPromptTokens: 16, MaxNewTokens: 4, MaxTotalTokens: 20},
	}
	backend, err := TextGeneratorBackend(gen)
	if err != nil {
		t.Fatal(err)
	}
	text, usage, err := backend.Generate(context.Background(), "ab", 3)
	if err != nil {
		t.Fatal(err)
	}
	// Teks kosong wajar: tokenizer fixture tidak memiliki vocab id→string,
	// yang dibuktikan adapter adalah jalur generate + hitungan token.
	if usage.CompletionTokens != 3 || usage.PromptTokens != 2 {
		t.Fatalf("text=%q usage=%+v", text, usage)
	}
	deltas := 0
	usage, err = backend.GenerateStream(context.Background(), "ab", 2, func(string) error { deltas++; return nil })
	if err != nil {
		t.Fatal(err)
	}
	if deltas != 2 || usage.CompletionTokens != 2 {
		t.Fatalf("deltas=%d usage=%+v", deltas, usage)
	}
	if _, err := TextGeneratorBackend(nil); err == nil {
		t.Fatal("generator nil harus ditolak")
	}
}

// TestRagEmbedderAdapter membuktikan adapter rag.Embedder menghasilkan
// vektor berdimensi konsisten lewat EmbedBackend.
func TestRagEmbedderAdapter(t *testing.T) {
	emb, err := rag.NewHashEmbedder(4, rag.MetricCosine)
	if err != nil {
		t.Fatal(err)
	}
	backend, err := RagEmbedderBackend(emb)
	if err != nil {
		t.Fatal(err)
	}
	vectors, err := backend.Embed(context.Background(), []string{"a", "b"})
	if err != nil {
		t.Fatal(err)
	}
	if len(vectors) != 2 || len(vectors[0]) != 4 {
		t.Fatalf("vectors=%v", vectors)
	}
	if _, err := RagEmbedderBackend(nil); err == nil {
		t.Fatal("embedder nil harus ditolak")
	}
}
