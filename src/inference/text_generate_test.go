package inference

import (
	"context"
	"testing"

	"github.com/adhitiad/gotorch/src/data"
	"github.com/adhitiad/gotorch/src/dtype"
	"github.com/adhitiad/gotorch/src/generation"
	"github.com/adhitiad/gotorch/src/tensor"
)

func fakeForward(_ context.Context, inputIDs []int64, _ *generation.KVCache) (*tensor.Tensor, *generation.KVCache, error) {
	// logits [1,1,vocab]; prefer next token = last input + 1 mod vocab
	vocab := 8
	last := int(inputIDs[len(inputIDs)-1])
	next := (last + 1) % vocab
	logits := make([]float32, vocab)
	logits[next] = 10
	t, err := tensor.NewTensor(dtype.Float32, 1, 1, int64(vocab))
	if err != nil {
		return nil, nil, err
	}
	if err := tensor.Write(t, logits); err != nil {
		_ = t.Close()
		return nil, nil, err
	}
	return t, nil, nil
}

func makeTestTokenizer(t *testing.T) data.Tokenizer {
	t.Helper()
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
		},
		8,
		nil,
	)
	if err != nil {
		t.Fatalf("NewTokenizerFunc: %v", err)
	}
	return tok
}

func TestTextGeneratorGenerateAndStream(t *testing.T) {
	tok := makeTestTokenizer(t)
	g := &TextGenerator{Tokenizer: tok, ForwardFn: fakeForward, Sampling: generation.SamplingConfig{Temperature: 0, RepetitionPenalty: 1, Seed: 42}, Limits: TextLimits{MaxBatchSize: 2, MaxPromptTokens: 16, MaxNewTokens: 4, MaxTotalTokens: 20}}
	var streamed []int64
	res, err := g.GenerateStream(context.Background(), TextRequest{Prompt: "ab", MaxNewTokens: 3}, func(r generation.GenerationResult) error {
		streamed = append(streamed, r.TokenID)
		return nil
	})
	if err != nil {
		t.Fatalf("GenerateStream: %v", err)
	}
	if len(res.GeneratedIDs) != 3 || len(streamed) != 3 {
		t.Fatalf("got generated=%d streamed=%d want 3", len(res.GeneratedIDs), len(streamed))
	}
	for i := range res.GeneratedIDs {
		if res.GeneratedIDs[i] != streamed[i] {
			t.Fatalf("mismatch at %d", i)
		}
	}
}

func TestTextGeneratorBatchAndLimits(t *testing.T) {
	g := &TextGenerator{ForwardFn: fakeForward, Sampling: generation.SamplingConfig{Temperature: 0, RepetitionPenalty: 1, Seed: 42}, Limits: TextLimits{MaxBatchSize: 1, MaxPromptTokens: 4, MaxNewTokens: 2, MaxTotalTokens: 6}}
	_, err := g.GenerateBatch(context.Background(), []TextRequest{{PromptIDs: []int64{1}}, {PromptIDs: []int64{2}}})
	if err == nil {
		t.Fatal("expected batch size limit error")
	}
	g.Limits.MaxBatchSize = 2
	_, err = g.Generate(context.Background(), TextRequest{PromptIDs: []int64{1, 2, 3, 4, 5}})
	if err == nil {
		t.Fatal("expected prompt token limit error")
	}
}
