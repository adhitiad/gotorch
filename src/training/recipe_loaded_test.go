package training

import (
	"context"
	"errors"
	"math"
	"math/rand"
	"strings"
	"testing"

	"github.com/adhitiad/gotorch/src/compute"
	"github.com/adhitiad/gotorch/src/data"
	"github.com/adhitiad/gotorch/src/dtype"
	"github.com/adhitiad/gotorch/src/errs"
	"github.com/adhitiad/gotorch/src/nn"
	"github.com/adhitiad/gotorch/src/tensor"
	"github.com/adhitiad/gotorch/src/transformer"
)

// t34StubTokenizer adalah tokenizer stub untuk binding: hanya VocabSize
// dan SpecialTokens yang relevan bagi konstruktor; Encode memindai
// special token ChatML lalu byte ASCII.
type t34StubTokenizer struct{ vocab int64 }

func (s t34StubTokenizer) specials() map[string]int64 {
	return map[string]int64{"<|im_start|>": 256, "<|im_end|>": 257, "<|endoftext|>": 258}
}

func (s t34StubTokenizer) Encode(ctx context.Context, text string) (*data.Encoding, error) {
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	specials := []struct {
		text string
		id   int64
	}{{"<|im_start|>", 256}, {"<|im_end|>", 257}, {"<|endoftext|>", 258}}
	var ids []int64
	var toks []string
	var offsets [][2]int64
	var mask []bool
	for i := 0; i < len(text); {
		matched := false
		for _, sp := range specials {
			if strings.HasPrefix(text[i:], sp.text) {
				ids = append(ids, sp.id)
				toks = append(toks, sp.text)
				offsets = append(offsets, [2]int64{int64(i), int64(i + len(sp.text))})
				mask = append(mask, true)
				i += len(sp.text)
				matched = true
				break
			}
		}
		if matched {
			continue
		}
		id := int64(text[i])
		if id >= 128 {
			id = 0
		}
		ids = append(ids, id)
		toks = append(toks, text[i:i+1])
		offsets = append(offsets, [2]int64{int64(i), int64(i + 1)})
		mask = append(mask, false)
		i++
	}
	return data.NewEncoding(ids, toks, offsets, mask)
}

func (s t34StubTokenizer) EncodeBatch(ctx context.Context, texts []string) ([]*data.Encoding, error) {
	out := make([]*data.Encoding, 0, len(texts))
	for _, text := range texts {
		enc, err := s.Encode(ctx, text)
		if err != nil {
			return nil, err
		}
		out = append(out, enc)
	}
	return out, nil
}

func (s t34StubTokenizer) Decode(ctx context.Context, ids []int64) (string, error) {
	var sb strings.Builder
	for _, id := range ids {
		if id < 128 {
			sb.WriteByte(byte(id))
		}
	}
	return sb.String(), nil
}

func (s t34StubTokenizer) VocabSize() int64 { return s.vocab }

func (s t34StubTokenizer) SpecialTokens() map[string]int64 { return s.specials() }

func (s t34StubTokenizer) ID(token string) int64 {
	if id, ok := s.specials()[token]; ok {
		return id
	}
	return -1
}

func (s t34StubTokenizer) Token(id int64) string {
	for name, specialID := range s.specials() {
		if specialID == id {
			return name
		}
	}
	return ""
}

func t34LoadedModel(t *testing.T, mutate func(*transformer.ModelConfig)) *transformer.DecoderOnlyModel {
	t.Helper()
	desc, ok := transformer.LookupArchitecture("decoder-only", transformer.ArchitectureVersion)
	if !ok {
		t.Fatal("decoder-only architecture not found")
	}
	cfg := transformer.ModelConfig{
		VocabularySize: 259, HiddenDim: 16, Layers: 1, QueryHeads: 2, KeyValueHeads: 1,
		HeadDim: 8, IntermediateDim: 32, MaxSeqLen: 64, DType: dtype.Float32,
		RNG: rand.New(rand.NewSource(7)),
	}
	if mutate != nil {
		mutate(&cfg)
	}
	model, err := transformer.NewDecoderOnlyModel("lm", desc, cfg)
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { _ = model.Close() })
	return model
}

func t34LoadedRecipeConfig() RecipeConfig {
	cfg := DefaultRecipeConfig()
	cfg.Epochs = 2
	cfg.Seed = 7
	cfg.LearningRate = 0.03
	cfg.Optimizer = "adam"
	cfg.Scheduler = "constant"
	cfg.BatchSize = 2
	return cfg
}

func t34LabeledLoader(t *testing.T) *data.DataLoader {
	t.Helper()
	ignore := data.LabelIgnoreIndex
	raw := []map[string]any{
		{
			"input_ids":      []int64{256, 97, 98, 257, 258, 258},
			"labels":         []int64{ignore, ignore, 98, 257, ignore, ignore},
			"loss_mask":      []bool{false, false, true, true, false, false},
			"attention_mask": []int64{1, 1, 1, 1, 0, 0},
			"prompt_len":     int64(2),
		},
		{
			"input_ids":      []int64{256, 99, 100, 101, 257, 258},
			"labels":         []int64{ignore, ignore, ignore, 101, 257, ignore},
			"loss_mask":      []bool{false, false, false, true, true, false},
			"attention_mask": []int64{1, 1, 1, 1, 1, 0},
			"prompt_len":     int64(3),
		},
	}
	samples := make([]data.Sample, 0, len(raw))
	for _, fields := range raw {
		sample, err := data.NewSample(fields)
		if err != nil {
			t.Fatal(err)
		}
		samples = append(samples, sample)
	}
	dataset := &recipeSliceDataset{samples: samples}
	t.Cleanup(func() { _ = dataset.Close() })
	sampler, err := data.NewSequentialSampler(int64(len(samples)))
	if err != nil {
		t.Fatal(err)
	}
	batcher, err := data.NewBatcher(2, data.KeepLast, data.DefaultCollate)
	if err != nil {
		t.Fatal(err)
	}
	loader, err := data.NewDataLoader(batcher, dataset, sampler, 1, 0)
	if err != nil {
		t.Fatal(err)
	}
	return loader
}

func t34Identity() LoadedModelIdentity {
	return LoadedModelIdentity{SourceRevision: "t34-scratch-rev", TokenizerRevision: "stub-t34/1", TemplateVersion: "chatml/1"}
}

func TestT34LoadedRecipeTrainsAndEvaluates(t *testing.T) {
	model := t34LoadedModel(t, nil)
	tokenizer := t34StubTokenizer{vocab: 259}
	loader := t34LabeledLoader(t)
	sampler, err := data.NewSequentialSampler(2)
	if err != nil {
		t.Fatal(err)
	}
	recipe, err := NewLoadedModelRecipe(t34LoadedRecipeConfig(), model, tokenizer, loader, sampler, t34Identity(), nil)
	if err != nil {
		t.Fatalf("NewLoadedModelRecipe: %v", err)
	}
	before := make(map[string][]float32)
	for _, named := range model.Parameters() {
		values, err := tensor.Read[float32](named.Parameter.Value())
		if err != nil {
			t.Fatal(err)
		}
		before[named.Name] = append([]float32(nil), values...)
	}
	result, err := recipe.Train(context.Background())
	if err != nil {
		t.Fatalf("Train: %v", err)
	}
	if result.EpochsCompleted != 2 {
		t.Fatalf("epochs completed = %d, want 2", result.EpochsCompleted)
	}
	changed := 0
	for _, named := range model.Parameters() {
		values, err := tensor.Read[float32](named.Parameter.Value())
		if err != nil {
			t.Fatal(err)
		}
		same := true
		for i, v := range values {
			if math.IsNaN(float64(v)) || math.IsInf(float64(v), 0) {
				t.Fatalf("parameter %s non-finite setelah train", named.Name)
			}
			if v != before[named.Name][i] {
				same = false
			}
		}
		if !same {
			changed++
		}
	}
	t.Logf("changed parameters: %d / %d", changed, len(before))
	if changed == 0 {
		t.Fatal("tidak ada parameter yang berubah setelah training")
	}
	first, err := recipe.Evaluate(context.Background())
	if err != nil {
		t.Fatalf("Evaluate: %v", err)
	}
	second, err := recipe.Evaluate(context.Background())
	if err != nil {
		t.Fatalf("Evaluate kedua: %v", err)
	}
	if !(first.Loss > 0) || math.IsNaN(first.Loss) || math.IsInf(first.Loss, 0) {
		t.Fatalf("eval loss=%g, want finite positive", first.Loss)
	}
	if first.Loss != second.Loss {
		t.Fatalf("eval tidak deterministik: %g vs %g", first.Loss, second.Loss)
	}
	if err := recipe.Close(); err != nil {
		t.Fatalf("Close: %v", err)
	}
	// Model borrowed tetap hidup setelah recipe ditutup.
	found := false
	for _, named := range model.Parameters() {
		if named.Parameter.Value() != nil {
			found = true
		}
	}
	if !found {
		t.Fatal("model borrowed tertutup oleh recipe")
	}
}

func TestT34LoadedRecipeRejections(t *testing.T) {
	loader := t34LabeledLoader(t)
	sampler, err := data.NewSequentialSampler(2)
	if err != nil {
		t.Fatal(err)
	}
	tokenizer := t34StubTokenizer{vocab: 259}

	float64Model := t34LoadedModel(t, func(cfg *transformer.ModelConfig) { cfg.DType = dtype.Float64 })
	if _, err := NewLoadedModelRecipe(t34LoadedRecipeConfig(), float64Model, tokenizer, loader, sampler, t34Identity(), nil); !errors.Is(err, errs.ErrUnsupportedDType) {
		t.Fatalf("float64: err=%v, want ErrUnsupportedDType", err)
	}

	model := t34LoadedModel(t, nil)
	if _, err := NewLoadedModelRecipe(t34LoadedRecipeConfig(), model, t34StubTokenizer{vocab: 100}, loader, sampler, t34Identity(), nil); !errors.Is(err, errs.ErrIncompatibleTokenizer) {
		t.Fatalf("vocab mismatch: err=%v, want ErrIncompatibleTokenizer", err)
	}

	noHead := false
	noHeadModel := t34LoadedModel(t, func(cfg *transformer.ModelConfig) { cfg.LMHead = &noHead })
	if _, err := NewLoadedModelRecipe(t34LoadedRecipeConfig(), noHeadModel, tokenizer, loader, sampler, t34Identity(), nil); !errors.Is(err, errs.ErrUnsupportedOperation) {
		t.Fatalf("no head: err=%v, want ErrUnsupportedOperation", err)
	}

	packedModel := t34LoadedModel(t, nil)
	rowBytes, err := compute.PackedRowBytes(compute.PackedGGMLF32, 16)
	if err != nil {
		t.Fatal(err)
	}
	packed, err := nn.NewPackedLinear("linear", nn.PackedLinearConfig{
		In: 16, Out: 259, Type: compute.PackedGGMLF32, Packed: make([]byte, rowBytes*259),
	})
	if err != nil {
		t.Fatal(err)
	}
	if err := packedModel.Head.ReplaceLinear(packed); err != nil {
		t.Fatal(err)
	}
	if _, err := NewLoadedModelRecipe(t34LoadedRecipeConfig(), packedModel, tokenizer, loader, sampler, t34Identity(), nil); !errors.Is(err, errs.ErrUnsupportedOperation) {
		t.Fatalf("packed head: err=%v, want ErrUnsupportedOperation", err)
	}
}
