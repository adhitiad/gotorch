package inference

import (
	"context"
	"errors"
	"sync"
	"testing"

	"github.com/adhitiad/gotorch/src/generation"
	"github.com/adhitiad/gotorch/src/memory"
	"github.com/adhitiad/gotorch/src/tensor"
	"github.com/adhitiad/gotorch/src/transformer"
)

// countingKVModel membungkus model GGUF nyata dan mencatat panjang input
// setiap langkah inkremental, untuk membuktikan reuse prefix (prefill
// parsial) vs prefill penuh pada test kunci semantik T30.2.
type countingKVModel struct {
	LoadedModel
	km     kvStateModel
	mu     sync.Mutex
	inputs []int
}

func (m *countingKVModel) forwardWithKVState(ctx context.Context, inputIDs []int64, state *transformer.KVState) (*tensor.Tensor, error) {
	m.mu.Lock()
	m.inputs = append(m.inputs, len(inputIDs))
	m.mu.Unlock()
	return m.km.forwardWithKVState(ctx, inputIDs, state)
}

func (m *countingKVModel) kvStateLayers() int { return m.km.kvStateLayers() }

func (m *countingKVModel) kvGeometry() (int64, int64) { return m.km.kvGeometry() }

func (m *countingKVModel) recordedInputs() []int {
	m.mu.Lock()
	defer m.mu.Unlock()
	return append([]int(nil), m.inputs...)
}

func (m *countingKVModel) resetRecorded() {
	m.mu.Lock()
	defer m.mu.Unlock()
	m.inputs = nil
}

func newCountingModel(t *testing.T, model LoadedModel) *countingKVModel {
	t.Helper()
	km, ok := model.(kvStateModel)
	if !ok {
		t.Fatal("loaded GGUF model must implement kvStateModel")
	}
	return &countingKVModel{LoadedModel: model, km: km}
}

func testPrefixKey(revision, adapter string) generation.PrefixCacheKey {
	return generation.PrefixCacheKey{
		ModelRevision:   revision,
		Tokenizer:       "bpe",
		Adapter:         adapter,
		DType:           "F32",
		Quantization:    "F32",
		PositionConfig:  "rope:theta=10000:max=8",
		AttentionConfig: "gqa:q2/kv2:d2",
		Tenant:          "local",
	}
}

func TestGGUFBlockMirrorMatchesLegacy(t *testing.T) {
	model := loadMinimalGGUFModelForKV(t)
	prompt := []int64{1, 2, 3}

	alloc := generation.NewKVBlockAllocator(generation.KVBlockConfig{BlockTokens: 2, MaxBlocks: 64}, nil)
	defer alloc.Close()
	blockGen, err := NewGGUFGenerator(model, nil, GGUFGeneratorOptions{
		Limits:         TextLimits{MaxBatchSize: 1, MaxPromptTokens: 8, MaxNewTokens: 4, MaxTotalTokens: 8},
		Sampling:       defaultSampling(),
		BlockAllocator: alloc,
	})
	if err != nil {
		t.Fatalf("NewGGUFGenerator block: %v", err)
	}
	defer blockGen.Close()
	blockResult, err := blockGen.GenerateIDs(context.Background(), prompt)
	if err != nil {
		t.Fatalf("block GenerateIDs: %v", err)
	}

	legacyGen := newKVTestGenerator(t, model)
	defer legacyGen.Close()
	legacyResult, err := legacyGen.GenerateIDs(context.Background(), prompt)
	if err != nil {
		t.Fatalf("legacy GenerateIDs: %v", err)
	}
	if len(blockResult.GeneratedIDs) != len(legacyResult.GeneratedIDs) {
		t.Fatalf("block generated %v, legacy %v", blockResult.GeneratedIDs, legacyResult.GeneratedIDs)
	}
	for i := range legacyResult.GeneratedIDs {
		if blockResult.GeneratedIDs[i] != legacyResult.GeneratedIDs[i] {
			t.Fatalf("token %d block %d vs legacy %d", i, blockResult.GeneratedIDs[i], legacyResult.GeneratedIDs[i])
		}
	}

	// Mirror manual pada cache blok: isi materialisasi harus sama dengan
	// mirror legacy setelah langkah yang sama.
	ctx := context.Background()
	blockCache, err := generation.NewKVCacheWithBlockAllocator(1, generation.CachePolicy{}, alloc)
	if err != nil {
		t.Fatalf("NewKVCacheWithBlockAllocator: %v", err)
	}
	defer blockCache.Close()
	legacyCache := generation.NewKVCache(1)
	defer legacyCache.Close()
	for _, step := range [][]int64{{1, 2, 3}, {4}, {5}} {
		logits, _, err := blockGen.ForwardFn(ctx, step, blockCache)
		if err != nil {
			t.Fatalf("block ForwardFn %v: %v", step, err)
		}
		_ = logits.Close()
		logits, _, err = legacyGen.ForwardFn(ctx, step, legacyCache)
		if err != nil {
			t.Fatalf("legacy ForwardFn %v: %v", step, err)
		}
		_ = logits.Close()
	}
	blockEntry := blockCache.Get(0)
	legacyEntry := legacyCache.Get(0)
	if blockEntry == nil || legacyEntry == nil {
		t.Fatal("mirror entry missing on one path")
	}
	defer blockEntry.Key.Close()
	defer blockEntry.Value.Close()
	blockVals, err := tensor.Read[float32](blockEntry.Key)
	if err != nil {
		t.Fatalf("read block mirror: %v", err)
	}
	legacyVals, err := tensor.Read[float32](legacyEntry.Key)
	if err != nil {
		t.Fatalf("read legacy mirror: %v", err)
	}
	assertLogitsClose(t, "block mirror vs legacy mirror key", blockVals, legacyVals)
	if n, _ := blockCache.LenAt(0); n != 5 {
		t.Fatalf("block mirror LenAt = %d, want 5", n)
	}
}

func TestGGUFBlockPrefixKeyMatchAndMismatch(t *testing.T) {
	model := loadMinimalGGUFModelForKV(t)
	counting := newCountingModel(t, model)
	alloc := generation.NewKVBlockAllocator(generation.KVBlockConfig{BlockTokens: 2, MaxBlocks: 256}, nil)
	defer alloc.Close()
	prefixCache := generation.NewPrefixCache(generation.PrefixCacheConfig{MaxEntries: 4, RequireSemanticKey: true})
	defer prefixCache.Close()

	newGen := func(key generation.PrefixCacheKey) *GGUFGenerator {
		gen, err := NewGGUFGenerator(counting, nil, GGUFGeneratorOptions{
			Limits:         TextLimits{MaxBatchSize: 1, MaxPromptTokens: 8, MaxNewTokens: 4, MaxTotalTokens: 8},
			Sampling:       defaultSampling(),
			BlockAllocator: alloc,
			PrefixCache:    prefixCache,
			PrefixCacheKey: key,
		})
		if err != nil {
			t.Fatalf("NewGGUFGenerator: %v", err)
		}
		t.Cleanup(func() { _ = gen.Close() })
		return gen
	}

	// GetLongest Generator hanya hit bila prompt tersimpan adalah prefix
	// dari prompt baru yang lebih panjang, jadi run 1 memakai prompt pendek.
	ctx := context.Background()
	keyA := testPrefixKey("llama-rev1", "")
	genA := newGen(keyA)

	// Run 1: prefill penuh atas [1 2]; prefix [1 2] tersimpan.
	counting.resetRecorded()
	if _, err := genA.GenerateIDs(ctx, []int64{1, 2}); err != nil {
		t.Fatalf("run1: %v", err)
	}
	inputs1 := counting.recordedInputs()
	if len(inputs1) == 0 || inputs1[0] != 2 {
		t.Fatalf("run1 first input len = %v, want [2 ...]", inputs1)
	}

	// Referensi tanpa prefix untuk prompt panjang.
	legacyGen := newKVTestGenerator(t, fullRecomputeOnlyModel{LoadedModel: model})
	defer legacyGen.Close()
	reference, err := legacyGen.GenerateIDs(ctx, []int64{1, 2, 3})
	if err != nil {
		t.Fatalf("reference GenerateIDs: %v", err)
	}

	// Run 2 (key cocok): prompt [1 2 3] hit prefix [1 2]; prefill hanya
	// suffix [3], token hasil sama dengan referensi penuh.
	counting.resetRecorded()
	second, err := genA.GenerateIDs(ctx, []int64{1, 2, 3})
	if err != nil {
		t.Fatalf("run2 matching key: %v", err)
	}
	inputs2 := counting.recordedInputs()
	if len(inputs2) == 0 || inputs2[0] != 1 {
		t.Fatalf("run2 first input len = %v, want suffix [1 ...] (prefix hit)", inputs2)
	}
	for i := range reference.GeneratedIDs {
		if second.GeneratedIDs[i] != reference.GeneratedIDs[i] {
			t.Fatalf("run2 tokens %v differ from reference %v", second.GeneratedIDs, reference.GeneratedIDs)
		}
	}

	// Run 3 (revisi model berbeda): tidak ada reuse, prefill penuh lagi.
	counting.resetRecorded()
	genB := newGen(testPrefixKey("llama-rev2", ""))
	third, err := genB.GenerateIDs(ctx, []int64{1, 2, 3})
	if err != nil {
		t.Fatalf("run3 mismatched revision: %v", err)
	}
	inputs3 := counting.recordedInputs()
	if len(inputs3) == 0 || inputs3[0] != 3 {
		t.Fatalf("run3 first input len = %v, want [3 ...] (no reuse across revisions)", inputs3)
	}
	for i := range reference.GeneratedIDs {
		if third.GeneratedIDs[i] != reference.GeneratedIDs[i] {
			t.Fatalf("run3 tokens %v differ from reference %v", third.GeneratedIDs, reference.GeneratedIDs)
		}
	}

	// Run 4 (adapter berbeda): juga tidak ada reuse.
	counting.resetRecorded()
	genC := newGen(testPrefixKey("llama-rev1", "lora-x"))
	if _, err := genC.GenerateIDs(ctx, []int64{1, 2, 3}); err != nil {
		t.Fatalf("run4 mismatched adapter: %v", err)
	}
	inputs4 := counting.recordedInputs()
	if len(inputs4) == 0 || inputs4[0] != 3 {
		t.Fatalf("run4 first input len = %v, want [3 ...] (no reuse across adapters)", inputs4)
	}
}

func TestGGUFBlockCancellationReleasesLeases(t *testing.T) {
	model := loadMinimalGGUFModelForKV(t)
	alloc := generation.NewKVBlockAllocator(generation.KVBlockConfig{BlockTokens: 2, MaxBlocks: 64}, nil)
	defer alloc.Close()
	gen, err := NewGGUFGenerator(model, nil, GGUFGeneratorOptions{
		Limits:         TextLimits{MaxBatchSize: 1, MaxPromptTokens: 8, MaxNewTokens: 4, MaxTotalTokens: 8},
		Sampling:       defaultSampling(),
		BlockAllocator: alloc,
	})
	if err != nil {
		t.Fatalf("NewGGUFGenerator: %v", err)
	}
	defer gen.Close()

	ctx, cancel := context.WithCancel(context.Background())
	emit := func(r generation.GenerationResult) error {
		cancel()
		return nil
	}
	if _, err := gen.GenerateStreamIDs(ctx, []int64{1, 2, 3}, emit); !errors.Is(err, context.Canceled) {
		t.Fatalf("cancelled stream: got %v, want context.Canceled", err)
	}
	if leased, _, _ := alloc.TensorBlockStats(); leased != 0 {
		t.Fatalf("leased blocks after cancellation = %d, want 0 (stream cleanup + cache close release leases)", leased)
	}
}

func TestGGUFBlockBudgetExhaustionIsolation(t *testing.T) {
	model := loadMinimalGGUFModelForKV(t)
	tinyBudget, err := memory.NewBudget(memory.BudgetConfig{Limits: memory.BudgetLimits{KVCacheBytes: 16}})
	if err != nil {
		t.Fatalf("NewBudget: %v", err)
	}
	tinyAlloc := generation.NewKVBlockAllocator(generation.KVBlockConfig{BlockTokens: 2, MaxBlocks: 64}, tinyBudget)
	defer tinyAlloc.Close()
	gen, err := NewGGUFGenerator(model, nil, GGUFGeneratorOptions{
		Limits:         TextLimits{MaxBatchSize: 1, MaxPromptTokens: 8, MaxNewTokens: 4, MaxTotalTokens: 8},
		Sampling:       defaultSampling(),
		BlockAllocator: tinyAlloc,
	})
	if err != nil {
		t.Fatalf("NewGGUFGenerator tiny: %v", err)
	}
	defer gen.Close()
	if _, err := gen.GenerateIDs(context.Background(), []int64{1, 2, 3}); !errors.Is(err, memory.ErrMemoryLimit) {
		t.Fatalf("tiny budget generate: got %v, want ErrMemoryLimit", err)
	}
	if leased, _, _ := tinyAlloc.TensorBlockStats(); leased != 0 {
		t.Fatalf("tiny allocator leased after failure = %d, want 0 (no leak)", leased)
	}

	// Request lain dengan allocator sehat tidak terpengaruh kegagalan tadi.
	roomyAlloc := generation.NewKVBlockAllocator(generation.KVBlockConfig{BlockTokens: 2, MaxBlocks: 64}, nil)
	defer roomyAlloc.Close()
	healthy, err := NewGGUFGenerator(model, nil, GGUFGeneratorOptions{
		Limits:         TextLimits{MaxBatchSize: 1, MaxPromptTokens: 8, MaxNewTokens: 4, MaxTotalTokens: 8},
		Sampling:       defaultSampling(),
		BlockAllocator: roomyAlloc,
	})
	if err != nil {
		t.Fatalf("NewGGUFGenerator healthy: %v", err)
	}
	defer healthy.Close()
	result, err := healthy.GenerateIDs(context.Background(), []int64{1, 2, 3})
	if err != nil {
		t.Fatalf("healthy generate after tiny failure: %v", err)
	}
	if len(result.GeneratedIDs) != 4 {
		t.Fatalf("healthy generated %d tokens, want 4", len(result.GeneratedIDs))
	}
}
