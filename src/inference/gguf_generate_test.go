package inference

import (
	"context"
	"errors"
	"testing"

	"github.com/adhitiad/gotorch/src/data"
	"github.com/adhitiad/gotorch/src/dtype"
	"github.com/adhitiad/gotorch/src/errs"
	"github.com/adhitiad/gotorch/src/generation"
	"github.com/adhitiad/gotorch/src/tensor"
)

// stubTokenizer adalah tokenizer dummy untuk tes generation.
type stubTokenizer struct {
	tokens map[string]int64
}

func (s *stubTokenizer) Encode(ctx context.Context, text string) (*data.Encoding, error) {
	ids := make([]int64, 0, len(text))
	toks := make([]string, 0, len(text))
	offs := make([][2]int64, 0, len(text))
	mask := make([]bool, 0, len(text))
	pos := int64(0)
	for _, ch := range text {
		id, ok := s.tokens[string(ch)]
		if !ok {
			id = int64(len(s.tokens))
			s.tokens[string(ch)] = id
		}
		ids = append(ids, id)
		toks = append(toks, string(ch))
		offs = append(offs, [2]int64{pos, pos + 1})
		mask = append(mask, false)
		pos++
	}
	return data.NewEncoding(ids, toks, offs, mask)
}

func (s *stubTokenizer) EncodeBatch(ctx context.Context, texts []string) ([]*data.Encoding, error) {
	result := make([]*data.Encoding, 0, len(texts))
	for _, t := range texts {
		enc, err := s.Encode(ctx, t)
		if err != nil {
			return nil, err
		}
		result = append(result, enc)
	}
	return result, nil
}

func (s *stubTokenizer) Decode(ctx context.Context, ids []int64) (string, error) {
	out := make([]byte, 0, len(ids))
	for _, id := range ids {
		out = append(out, byte(id))
	}
	return string(out), nil
}

func (s *stubTokenizer) VocabSize() int64 { return int64(len(s.tokens)) }
func (s *stubTokenizer) SpecialTokens() map[string]int64 {
	return map[string]int64{}
}
func (s *stubTokenizer) ID(token string) int64 {
	if id, ok := s.tokens[token]; ok {
		return id
	}
	return -1
}
func (s *stubTokenizer) Token(id int64) string {
	for tok, i := range s.tokens {
		if i == id {
			return tok
		}
	}
	return ""
}

// stubGenModel adalah model dummy yang mengimplementasikan LoadedModel.
// Forward mengembalikan logits dummy [1, seq, vocab] dengan nilai konstan.
type stubGenModel struct {
	desc  *ModelDescriptor
	man   *ModelManifest
	vocab int64
}

func (m *stubGenModel) Descriptor() *ModelDescriptor { return m.desc }
func (m *stubGenModel) Manifest() *ModelManifest     { return m.man }
func (m *stubGenModel) Tokenizer() data.Tokenizer    { return nil }
func (m *stubGenModel) Forward(ctx context.Context, inputIDs []int64, cache any) (any, any, error) {
	if ctx == nil {
		return nil, nil, errs.ErrInvalidArgument
	}
	if len(inputIDs) == 0 {
		return nil, nil, errs.ErrInvalidArgument
	}
	// Logits: [1, seq, vocab], nilai konstan 1.0 untuk token 0, 0.0 untuk lainnya.
	dims := []int64{1, int64(len(inputIDs)), m.vocab}
	values := make([]float32, 0, len(inputIDs)*int(m.vocab))
	for range inputIDs {
		for j := int64(0); j < m.vocab; j++ {
			if j == 0 {
				values = append(values, 1.0)
			} else {
				values = append(values, 0.0)
			}
		}
	}
	t, err := tensor.NewTensor(dtype.Float32, dims...)
	if err != nil {
		return nil, nil, err
	}
	if err := tensor.Write(t, values); err != nil {
		_ = t.Close()
		return nil, nil, err
	}
	return t, nil, nil
}
func (m *stubGenModel) Close(ctx context.Context) error { return nil }

func newStubGenModel(vocab int64) *stubGenModel {
	return &stubGenModel{
		desc: &ModelDescriptor{
			ID:             "stub",
			Version:        1,
			Kind:           "decoder-only",
			Format:         ModelFormatGGUF,
			VocabularySize: vocab,
			HiddenSize:     4,
			Layers:         1,
			QueryHeads:     1,
		},
		man: &ModelManifest{
			Architecture:      "stub",
			DescriptorID:      "stub",
			DescriptorVersion: 1,
			InferenceModes:    []string{"forward"},
		},
		vocab: vocab,
	}
}

func defaultSampling() generation.SamplingConfig {
	return generation.SamplingConfig{
		Temperature:       0,
		TopK:              0,
		TopP:              0,
		RepetitionPenalty: 1.0,
		Seed:              42,
	}
}

func TestNewGGUFGeneratorRejects(t *testing.T) {
	if _, err := NewGGUFGenerator(nil, nil, GGUFGeneratorOptions{}); !errors.Is(err, errs.ErrInvalidArgument) {
		t.Fatalf("nil model: got %v, want ErrInvalidArgument", err)
	}
	model := newStubGenModel(10)
	if _, err := NewGGUFGenerator(model, nil, GGUFGeneratorOptions{RequireTokenizer: true}); !errors.Is(err, errs.ErrInvalidArgument) {
		t.Fatalf("nil tokenizer with RequireTokenizer: got %v, want ErrInvalidArgument", err)
	}
}

func TestGGUFGeneratorGenerate(t *testing.T) {
	model := newStubGenModel(10)
	tok := &stubTokenizer{tokens: map[string]int64{"a": 0, "b": 1, "c": 2}}
	gen, err := NewGGUFGenerator(model, tok, GGUFGeneratorOptions{
		Limits:   TextLimits{MaxBatchSize: 1, MaxPromptTokens: 10, MaxNewTokens: 5, MaxTotalTokens: 15},
		Sampling: defaultSampling(),
	})
	if err != nil {
		t.Fatalf("NewGGUFGenerator: %v", err)
	}

	result, err := gen.Generate(context.Background(), "abc")
	if err != nil {
		t.Fatalf("Generate: %v", err)
	}
	if len(result.PromptTokenIDs) != 3 {
		t.Fatalf("prompt tokens: got %d, want 3", len(result.PromptTokenIDs))
	}
	if len(result.GeneratedIDs) == 0 {
		t.Fatal("no generated tokens")
	}
	if result.Text == "" {
		t.Fatal("empty generated text")
	}
}

func TestGGUFGeneratorGenerateIDs(t *testing.T) {
	model := newStubGenModel(10)
	gen, err := NewGGUFGenerator(model, nil, GGUFGeneratorOptions{
		Limits:   TextLimits{MaxBatchSize: 1, MaxPromptTokens: 10, MaxNewTokens: 3, MaxTotalTokens: 13},
		Sampling: defaultSampling(),
	})
	if err != nil {
		t.Fatalf("NewGGUFGenerator: %v", err)
	}

	result, err := gen.GenerateIDs(context.Background(), []int64{0, 1, 2})
	if err != nil {
		t.Fatalf("GenerateIDs: %v", err)
	}
	if len(result.PromptTokenIDs) != 3 {
		t.Fatalf("prompt tokens: got %d, want 3", len(result.PromptTokenIDs))
	}
	if len(result.GeneratedIDs) == 0 {
		t.Fatal("no generated tokens")
	}
}

func TestGGUFGeneratorGenerateStream(t *testing.T) {
	model := newStubGenModel(10)
	tok := &stubTokenizer{tokens: map[string]int64{"a": 0, "b": 1}}
	gen, err := NewGGUFGenerator(model, tok, GGUFGeneratorOptions{
		Limits:   TextLimits{MaxBatchSize: 1, MaxPromptTokens: 10, MaxNewTokens: 3, MaxTotalTokens: 13},
		Sampling: defaultSampling(),
	})
	if err != nil {
		t.Fatalf("NewGGUFGenerator: %v", err)
	}

	results, err := gen.GenerateStream(context.Background(), "ab", func(r generation.GenerationResult) error {
		return nil
	})
	if err != nil {
		t.Fatalf("GenerateStream: %v", err)
	}
	if len(results) == 0 {
		t.Fatal("no streaming results")
	}
}

func TestGGUFGeneratorRejectsLimits(t *testing.T) {
	model := newStubGenModel(10)
	gen, err := NewGGUFGenerator(model, nil, GGUFGeneratorOptions{
		Limits:   TextLimits{MaxBatchSize: 1, MaxPromptTokens: 2, MaxNewTokens: 1, MaxTotalTokens: 3},
		Sampling: defaultSampling(),
	})
	if err != nil {
		t.Fatalf("NewGGUFGenerator: %v", err)
	}

	// Prompt terlalu panjang.
	if _, err := gen.GenerateIDs(context.Background(), []int64{0, 1, 2}); !errors.Is(err, errs.ErrResourceExhausted) {
		t.Fatalf("long prompt: got %v, want ErrResourceExhausted", err)
	}
}

func TestGGUFGeneratorNilTokenizerTextPrompt(t *testing.T) {
	model := newStubGenModel(10)
	gen, err := NewGGUFGenerator(model, nil, GGUFGeneratorOptions{
		Limits:   TextLimits{MaxBatchSize: 1, MaxPromptTokens: 10, MaxNewTokens: 1, MaxTotalTokens: 11},
		Sampling: defaultSampling(),
	})
	if err != nil {
		t.Fatalf("NewGGUFGenerator: %v", err)
	}
	if _, err := gen.Generate(context.Background(), "hello"); !errors.Is(err, errs.ErrInvalidArgument) {
		t.Fatalf("nil tokenizer text prompt: got %v, want ErrInvalidArgument", err)
	}
}

func TestGGUFGeneratorStopOnToken(t *testing.T) {
	model := newStubGenModel(10)
	gen, err := NewGGUFGenerator(model, nil, GGUFGeneratorOptions{
		Limits:       TextLimits{MaxBatchSize: 1, MaxPromptTokens: 10, MaxNewTokens: 5, MaxTotalTokens: 15},
		Sampling:     defaultSampling(),
		StopTokenIDs: []int64{0},
	})
	if err != nil {
		t.Fatalf("NewGGUFGenerator: %v", err)
	}

	result, err := gen.GenerateIDs(context.Background(), []int64{1, 2})
	if err != nil {
		t.Fatalf("GenerateIDs: %v", err)
	}
	// Token 0 adalah hasil logits konstan, jadi segera berhenti.
	if len(result.GeneratedIDs) != 1 {
		t.Fatalf("expected 1 generated token (stop on 0), got %d", len(result.GeneratedIDs))
	}
	if result.GeneratedIDs[0] != 0 {
		t.Fatalf("generated token: got %d, want 0", result.GeneratedIDs[0])
	}
}
