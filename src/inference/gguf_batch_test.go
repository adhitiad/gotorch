package inference

import (
	"context"
	"errors"
	"strings"
	"testing"

	"github.com/adhitiad/gotorch/src/data"
	"github.com/adhitiad/gotorch/src/dtype"
	"github.com/adhitiad/gotorch/src/errs"
	"github.com/adhitiad/gotorch/src/generation"
	"github.com/adhitiad/gotorch/src/interop"
	"github.com/adhitiad/gotorch/src/tensor"
)

func batchDesc() *ModelDescriptor {
	return &ModelDescriptor{
		ID:                    "llama",
		Version:               1,
		Kind:                  "decoder-only",
		Format:                ModelFormatGGUF,
		QuantType:             "Q4_0",
		DType:                 "F32",
		VocabularySize:        16,
		HiddenSize:            4,
		Layers:                1,
		QueryHeads:            2,
		KeyValueHeads:         2,
		MaxPositionEmbeddings: 8,
		ContextLimit:          8,
	}
}

func TestEvaluateBatchCompatibilityCompatible(t *testing.T) {
	report, err := EvaluateBatchCompatibility(batchDesc(), BatchCompatibilityInput{
		BatchSize:     2,
		MaxBatchSize:  4,
		PromptLengths: []int64{3, 5},
		MaxNewTokens:  2,
	})
	if err != nil {
		t.Fatalf("EvaluateBatchCompatibility: %v", err)
	}
	if !report.Compatible {
		t.Fatalf("expected compatible, reasons=%v", report.Reasons)
	}
	if report.ExecutionMode != "sequential-incremental" {
		t.Fatalf("execution mode = %q", report.ExecutionMode)
	}
	if report.MaxSequence != 7 {
		t.Fatalf("max sequence = %d, want 7", report.MaxSequence)
	}
	if report.DType != "F32" || report.QuantType != "Q4_0" {
		t.Fatalf("report dtype/quant = %s/%s", report.DType, report.QuantType)
	}
	if report.CacheLayout != string(CacheLayoutKVCache) {
		t.Fatalf("cache layout = %q", report.CacheLayout)
	}
}

func TestEvaluateBatchCompatibilityRejects(t *testing.T) {
	base := BatchCompatibilityInput{
		BatchSize:     2,
		MaxBatchSize:  4,
		PromptLengths: []int64{2, 2},
		MaxNewTokens:  1,
	}
	cases := []struct {
		name   string
		mutate func(desc *ModelDescriptor, in *BatchCompatibilityInput)
		want   string
	}{
		{"batch too large", func(d *ModelDescriptor, in *BatchCompatibilityInput) {
			in.BatchSize = 5
			in.PromptLengths = []int64{1, 1, 1, 1, 1}
		}, "exceeds max batch size"},
		{"dtype f16 compute", func(d *ModelDescriptor, in *BatchCompatibilityInput) {
			d.DType = "F16"
		}, "compute dtype"},
		{"k-quant not decodable", func(d *ModelDescriptor, in *BatchCompatibilityInput) {
			d.QuantType = "Q4_K"
		}, "quantization type"},
		{"unknown quant", func(d *ModelDescriptor, in *BatchCompatibilityInput) {
			d.QuantType = "INT4"
		}, "quantization type"},
		{"encoder kind", func(d *ModelDescriptor, in *BatchCompatibilityInput) {
			d.Kind = "encoder"
		}, "model kind"},
		{"sequence exceeds context", func(d *ModelDescriptor, in *BatchCompatibilityInput) {
			in.PromptLengths = []int64{7, 2}
			in.MaxNewTokens = 2
		}, "context limit"},
		{"unknown layout", func(d *ModelDescriptor, in *BatchCompatibilityInput) {
			in.CacheLayout = CacheLayout("bogus")
		}, "unknown cache layout"},
		{"evict-oldest policy", func(d *ModelDescriptor, in *BatchCompatibilityInput) {
			in.CachePolicy = generation.CachePolicy{Capacity: 16, Eviction: generation.CacheEvictionOldest}
		}, "evict-oldest"},
		{"cache capacity too small", func(d *ModelDescriptor, in *BatchCompatibilityInput) {
			in.CachePolicy = generation.CachePolicy{Capacity: 2, Eviction: generation.CacheEvictionReject}
		}, "cache capacity"},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			desc := batchDesc()
			in := base
			tc.mutate(desc, &in)
			report, err := EvaluateBatchCompatibility(desc, in)
			if err != nil {
				t.Fatalf("EvaluateBatchCompatibility: %v", err)
			}
			if report.Compatible {
				t.Fatalf("expected incompatible, report=%+v", report)
			}
			if report.ExecutionMode != "rejected" {
				t.Fatalf("execution mode = %q, want rejected", report.ExecutionMode)
			}
			joined := strings.Join(report.Reasons, "; ")
			if !strings.Contains(joined, tc.want) {
				t.Fatalf("reasons = %q, want substring %q", joined, tc.want)
			}
		})
	}
}

func TestEvaluateBatchCompatibilityInvalidRequests(t *testing.T) {
	if _, err := EvaluateBatchCompatibility(nil, BatchCompatibilityInput{BatchSize: 1, MaxBatchSize: 1}); !errors.Is(err, errs.ErrInvalidArgument) {
		t.Fatalf("nil desc: got %v, want ErrInvalidArgument", err)
	}
	if _, err := EvaluateBatchCompatibility(batchDesc(), BatchCompatibilityInput{BatchSize: 0, MaxBatchSize: 1}); !errors.Is(err, errs.ErrInvalidArgument) {
		t.Fatalf("zero batch: got %v, want ErrInvalidArgument", err)
	}
	if _, err := EvaluateBatchCompatibility(batchDesc(), BatchCompatibilityInput{BatchSize: 2, MaxBatchSize: 4, PromptLengths: []int64{1}}); !errors.Is(err, errs.ErrInvalidArgument) {
		t.Fatalf("length mismatch: got %v, want ErrInvalidArgument", err)
	}
	if _, err := EvaluateBatchCompatibility(batchDesc(), BatchCompatibilityInput{BatchSize: 1, MaxBatchSize: 1, PromptLengths: []int64{-1}}); !errors.Is(err, errs.ErrInvalidArgument) {
		t.Fatalf("negative length: got %v, want ErrInvalidArgument", err)
	}
}

func TestBatchCompatibleQuantTypesUseRegistry(t *testing.T) {
	// Semua tipe decodable dari registry GGML harus kompatibel; tipe
	// size-only (K-quants selain Q6_K sejak TASK_36 T36.1) tidak kompatibel.
	set := batchCompatibleQuantTypes()
	for _, typ := range interop.GGMLTypes() {
		if _, ok := set[strings.ToUpper(typ.String())]; !ok {
			t.Fatalf("decodable type %s missing from batch-compatible set", typ)
		}
	}
	if _, ok := set["Q4_K"]; ok {
		t.Fatal("Q4_K (size-only) must not be batch-compatible")
	}
}

func TestGGUFGeneratorGenerateBatchIDs(t *testing.T) {
	model := newStubGenModel(10)
	model.desc = batchDesc()
	model.desc.VocabularySize = 10
	gen, err := NewGGUFGenerator(model, nil, GGUFGeneratorOptions{
		Limits:   TextLimits{MaxBatchSize: 4, MaxPromptTokens: 10, MaxNewTokens: 2, MaxTotalTokens: 16},
		Sampling: defaultSampling(),
	})
	if err != nil {
		t.Fatalf("NewGGUFGenerator: %v", err)
	}
	results, err := gen.GenerateBatchIDs(context.Background(), [][]int64{{0, 1}, {2}})
	if err != nil {
		t.Fatalf("GenerateBatchIDs: %v", err)
	}
	if _, err := gen.GenerateBatchIDs(context.Background(), [][]int64{{0}, {}}); !errors.Is(err, errs.ErrInvalidArgument) {
		t.Fatalf("empty prompt in batch: got %v, want ErrInvalidArgument", err)
	}
	if len(results) != 2 {
		t.Fatalf("results = %d, want 2", len(results))
	}
	for i, r := range results {
		if len(r.GeneratedIDs) == 0 {
			t.Fatalf("result %d has no generated tokens", i)
		}
	}
}

func TestGGUFGeneratorGenerateBatchRejectsIncompatible(t *testing.T) {
	model := newStubGenModel(10)
	model.desc = batchDesc()
	gen, err := NewGGUFGenerator(model, nil, GGUFGeneratorOptions{
		Limits:   TextLimits{MaxBatchSize: 1, MaxPromptTokens: 10, MaxNewTokens: 2, MaxTotalTokens: 16},
		Sampling: defaultSampling(),
	})
	if err != nil {
		t.Fatalf("NewGGUFGenerator: %v", err)
	}
	if _, err := gen.GenerateBatchIDs(context.Background(), [][]int64{{0}, {1}}); !errors.Is(err, errs.ErrUnsupportedOperation) {
		t.Fatalf("oversized batch: got %v, want ErrUnsupportedOperation", err)
	}
}

func TestGGUFGeneratorGenerateBatchText(t *testing.T) {
	model := newStubGenModel(10)
	model.desc = batchDesc()
	tok := &stubTokenizer{tokens: map[string]int64{"a": 0, "b": 1}}
	gen, err := NewGGUFGenerator(model, tok, GGUFGeneratorOptions{
		Limits:   TextLimits{MaxBatchSize: 4, MaxPromptTokens: 10, MaxNewTokens: 2, MaxTotalTokens: 16},
		Sampling: defaultSampling(),
	})
	if err != nil {
		t.Fatalf("NewGGUFGenerator: %v", err)
	}
	results, err := gen.GenerateBatch(context.Background(), []string{"a", "b"})
	if err != nil {
		t.Fatalf("GenerateBatch: %v", err)
	}
	if len(results) != 2 {
		t.Fatalf("results = %d, want 2", len(results))
	}
}

// historyLengthModel mengembalikan logits yang argmax-nya adalah panjang
// history penuh, sehingga tes dapat membuktikan forward memakai seluruh
// history (bukan hanya token terakhir).
type historyLengthModel struct {
	desc  *ModelDescriptor
	man   *ModelManifest
	vocab int64
}

func (m *historyLengthModel) Descriptor() *ModelDescriptor { return m.desc }
func (m *historyLengthModel) Manifest() *ModelManifest     { return m.man }
func (m *historyLengthModel) Tokenizer() data.Tokenizer    { return nil }
func (m *historyLengthModel) Forward(ctx context.Context, inputIDs []int64, cache any) (any, any, error) {
	if ctx == nil {
		return nil, nil, errs.ErrInvalidArgument
	}
	if len(inputIDs) == 0 {
		return nil, nil, errs.ErrInvalidArgument
	}
	dims := []int64{1, int64(len(inputIDs)), m.vocab}
	values := make([]float32, len(inputIDs)*int(m.vocab))
	// Posisi terakhir: argmax = len(history) % vocab.
	last := (len(inputIDs) - 1) * int(m.vocab)
	values[last+len(inputIDs)%int(m.vocab)] = 1.0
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
func (m *historyLengthModel) Close(ctx context.Context) error { return nil }

func TestGGUFGeneratorForwardUsesFullHistory(t *testing.T) {
	desc := batchDesc()
	desc.MaxPositionEmbeddings = 64
	desc.ContextLimit = 64
	model := &historyLengthModel{
		desc: desc,
		man: &ModelManifest{
			Architecture:      "stub",
			DescriptorID:      "stub",
			DescriptorVersion: 1,
			InferenceModes:    []string{"forward"},
		},
		vocab: 16,
	}
	gen, err := NewGGUFGenerator(model, nil, GGUFGeneratorOptions{
		Limits:   TextLimits{MaxBatchSize: 1, MaxPromptTokens: 10, MaxNewTokens: 3, MaxTotalTokens: 16},
		Sampling: defaultSampling(),
	})
	if err != nil {
		t.Fatalf("NewGGUFGenerator: %v", err)
	}
	// Prompt len 3 -> token pertama = 3%16=3 (history 3)
	// decode: history 4 -> 4; history 5 -> 5.
	// Dengan bug lama (tanpa history) hasilnya akan [3,1,1].
	result, err := gen.GenerateIDs(context.Background(), []int64{7, 8, 9})
	if err != nil {
		t.Fatalf("GenerateIDs: %v", err)
	}
	want := []int64{3, 4, 5}
	if len(result.GeneratedIDs) != len(want) {
		t.Fatalf("generated = %v, want %v", result.GeneratedIDs, want)
	}
	for i := range want {
		if result.GeneratedIDs[i] != want[i] {
			t.Fatalf("generated = %v, want %v", result.GeneratedIDs, want)
		}
	}
}

func TestGGUFForwardFnDirectHistory(t *testing.T) {
	desc := batchDesc()
	model := &historyLengthModel{desc: desc, man: &ModelManifest{Architecture: "stub", DescriptorID: "stub", DescriptorVersion: 1, InferenceModes: []string{"forward"}}, vocab: 16}
	gen, err := NewGGUFGenerator(model, nil, GGUFGeneratorOptions{Sampling: defaultSampling()})
	if err != nil {
		t.Fatalf("NewGGUFGenerator: %v", err)
	}
	cache := generation.NewKVCache(0)
	defer cache.Close()
	logits1, _, err := gen.ForwardFn(context.Background(), []int64{1, 2}, cache)
	if err != nil {
		t.Fatalf("ForwardFn call 1: %v", err)
	}
	meta1, _ := logits1.Metadata()
	if dims := meta1.Shape().Dims(); len(dims) != 3 || dims[1] != 2 {
		t.Fatalf("first logits dims = %v, want [1 2 vocab]", dims)
	}
	_ = logits1.Close()
	logits2, _, err := gen.ForwardFn(context.Background(), []int64{3}, cache)
	if err != nil {
		t.Fatalf("ForwardFn call 2: %v", err)
	}
	defer logits2.Close()
	meta2, _ := logits2.Metadata()
	if dims := meta2.Shape().Dims(); len(dims) != 3 || dims[1] != 3 {
		t.Fatalf("second logits dims = %v, want [1 3 vocab] (full history)", dims)
	}
}

func TestGGUFGeneratorContextLimitEnforced(t *testing.T) {
	model := newStubGenModel(10)
	model.desc = batchDesc() // context limit 8
	model.desc.VocabularySize = 10
	gen, err := NewGGUFGenerator(model, nil, GGUFGeneratorOptions{
		Limits:   TextLimits{MaxBatchSize: 1, MaxPromptTokens: 10, MaxNewTokens: 4, MaxTotalTokens: 16},
		Sampling: defaultSampling(),
	})
	if err != nil {
		t.Fatalf("NewGGUFGenerator: %v", err)
	}
	// Prompt 5 + maxNew 4 = 9 > context 8.
	if _, err := gen.GenerateIDs(context.Background(), []int64{0, 1, 2, 3, 4}); !errors.Is(err, errs.ErrResourceExhausted) {
		t.Fatalf("context limit: got %v, want ErrResourceExhausted", err)
	}
}
