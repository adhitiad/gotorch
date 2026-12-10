package inference

import (
	"context"
	"errors"
	"math"
	"os"
	"path/filepath"
	"sync"
	"testing"

	"github.com/adhitiad/gotorch/src/dtype"
	"github.com/adhitiad/gotorch/src/errs"
	"github.com/adhitiad/gotorch/src/generation"
	"github.com/adhitiad/gotorch/src/interop"
	"github.com/adhitiad/gotorch/src/tensor"
)

// fullRecomputeOnlyModel menyembunyikan kemampuan forward berstate dari
// model GGUF sehingga GGUFGenerator memakai jalur fallback full-recompute.
// Dipakai sebagai referensi paritas untuk jalur inkremental (T30.1).
type fullRecomputeOnlyModel struct {
	LoadedModel
}

func loadMinimalGGUFModelForKV(t *testing.T) LoadedModel {
	t.Helper()
	data := buildMinimalGGUF(t)
	dir := t.TempDir()
	path := filepath.Join(dir, "model.gguf")
	if err := os.WriteFile(path, data, 0o600); err != nil {
		t.Fatalf("write GGUF: %v", err)
	}
	file, err := interop.ParseGGUFFile(path, interop.DefaultGGUFLimits())
	if err != nil {
		t.Fatalf("ParseGGUFFile: %v", err)
	}
	t.Cleanup(func() { _ = file.Close() })
	tensorInfos := make([]TensorInfo, 0, len(file.TensorNames()))
	for _, name := range file.TensorNames() {
		info, ok := file.Tensor(name)
		if !ok {
			t.Fatalf("tensor %q not found", name)
		}
		dims := make([]int64, len(info.Dimensions))
		for i, d := range info.Dimensions {
			dims[i] = int64(d)
		}
		tensorInfos = append(tensorInfos, TensorInfo{Name: info.Name, DType: "F32", Dimensions: dims, ByteSize: info.ByteSize, QuantType: "none"})
	}
	art := &ModelArtifact{Format: ModelFormatGGUF, Path: path, TensorInfos: tensorInfos}
	loader, err := NewGGUFModelLoader(art, file, LoadOptions{DType: "F32"})
	if err != nil {
		t.Fatalf("NewGGUFModelLoader: %v", err)
	}
	model, err := loader.Load(context.Background())
	if err != nil {
		t.Fatalf("Load: %v", err)
	}
	t.Cleanup(func() { _ = model.Close(context.Background()) })
	return model
}

func newKVTestGenerator(t *testing.T, model LoadedModel) *GGUFGenerator {
	t.Helper()
	gen, err := NewGGUFGenerator(model, nil, GGUFGeneratorOptions{
		Limits:   TextLimits{MaxBatchSize: 1, MaxPromptTokens: 8, MaxNewTokens: 4, MaxTotalTokens: 8},
		Sampling: defaultSampling(),
	})
	if err != nil {
		t.Fatalf("NewGGUFGenerator: %v", err)
	}
	return gen
}

func lastLogitsRow(t *testing.T, logits *tensor.Tensor) []float32 {
	t.Helper()
	meta, err := logits.Metadata()
	if err != nil {
		t.Fatalf("Metadata: %v", err)
	}
	dims := meta.Shape().Dims()
	if meta.DType() != dtype.Float32 || len(dims) != 3 {
		t.Fatalf("logits dtype/shape = %s %v, want float32 [1 seq vocab]", meta.DType(), dims)
	}
	values, err := tensor.Read[float32](logits)
	if err != nil {
		t.Fatalf("Read: %v", err)
	}
	vocab := dims[2]
	return values[len(values)-int(vocab):]
}

func assertLogitsClose(t *testing.T, label string, got, want []float32) {
	t.Helper()
	if len(got) != len(want) {
		t.Fatalf("%s: got %d values, want %d", label, len(got), len(want))
	}
	for i := range want {
		diff := math.Abs(float64(got[i] - want[i]))
		limit := 1e-5 + 1e-5*math.Abs(float64(want[i]))
		if math.IsNaN(diff) || diff > limit {
			t.Fatalf("%s[%d]: got %g, want %g (diff %g)", label, i, got[i], want[i], diff)
		}
	}
}

func TestGGUFIncrementalMatchesFullRecomputeGreedy(t *testing.T) {
	model := loadMinimalGGUFModelForKV(t)
	prompt := []int64{1, 2, 3}

	incGen := newKVTestGenerator(t, model)
	incResult, err := incGen.GenerateIDs(context.Background(), prompt)
	if err != nil {
		t.Fatalf("incremental GenerateIDs: %v", err)
	}
	if len(incResult.GeneratedIDs) != 4 {
		t.Fatalf("incremental generated %d tokens, want 4 (maxNew)", len(incResult.GeneratedIDs))
	}

	refGen := newKVTestGenerator(t, fullRecomputeOnlyModel{LoadedModel: model})
	refResult, err := refGen.GenerateIDs(context.Background(), prompt)
	if err != nil {
		t.Fatalf("full-recompute GenerateIDs: %v", err)
	}
	if len(refResult.GeneratedIDs) != len(incResult.GeneratedIDs) {
		t.Fatalf("token count incremental %d vs reference %d", len(incResult.GeneratedIDs), len(refResult.GeneratedIDs))
	}
	for i := range refResult.GeneratedIDs {
		if incResult.GeneratedIDs[i] != refResult.GeneratedIDs[i] {
			t.Fatalf("generated[%d] incremental %d, reference %d (all inc=%v ref=%v)",
				i, incResult.GeneratedIDs[i], refResult.GeneratedIDs[i], incResult.GeneratedIDs, refResult.GeneratedIDs)
		}
	}
}

func TestGGUFIncrementalManualForwardMatchesFullHistory(t *testing.T) {
	model := loadMinimalGGUFModelForKV(t)
	gen := newKVTestGenerator(t, model)
	defer gen.Close()
	refGen := newKVTestGenerator(t, fullRecomputeOnlyModel{LoadedModel: model})

	ctx := context.Background()
	// Inkremental: prefill 3 token, lalu decode 1+1.
	cache := generation.NewKVCache(1)
	defer cache.Close()
	steps := [][]int64{{1, 2, 3}, {4}, {5}}
	var incLast []float32
	for _, step := range steps {
		logits, _, err := gen.ForwardFn(ctx, step, cache)
		if err != nil {
			t.Fatalf("incremental ForwardFn %v: %v", step, err)
		}
		incLast = lastLogitsRow(t, logits)
		_ = logits.Close()
	}
	// Mirror harus berisi 5 token dalam layout [batch, seq, kvHeads*headDim].
	entry := cache.Get(0)
	if entry == nil || entry.Key == nil {
		t.Fatal("generation cache layer 0 not mirrored after incremental steps")
	}
	meta, err := entry.Key.Metadata()
	if err != nil {
		t.Fatalf("mirror Metadata: %v", err)
	}
	if dims := meta.Shape().Dims(); len(dims) != 3 || dims[0] != 1 || dims[1] != 5 || dims[2] != 4 {
		t.Fatalf("mirror key dims = %v, want [1 5 4]", dims)
	}

	// Referensi: satu panggilan full-history atas [1 2 3 4 5]; baris terakhir
	// harus sama dengan decode inkremental terakhir.
	refCache := generation.NewKVCache(0)
	defer refCache.Close()
	refLogits, _, err := refGen.ForwardFn(ctx, []int64{1, 2, 3, 4, 5}, refCache)
	if err != nil {
		t.Fatalf("reference ForwardFn: %v", err)
	}
	defer refLogits.Close()
	refLast := lastLogitsRow(t, refLogits)
	assertLogitsClose(t, "incremental decode vs full history last row", incLast, refLast)
}

func TestGGUFIncrementalPrefixSeedReconstruction(t *testing.T) {
	model := loadMinimalGGUFModelForKV(t)
	gen := newKVTestGenerator(t, model)
	defer gen.Close()
	ctx := context.Background()

	cacheA := generation.NewKVCache(1)
	defer cacheA.Close()
	steps := [][]int64{{1, 2, 3}}
	for _, step := range steps {
		logits, _, err := gen.ForwardFn(ctx, step, cacheA)
		if err != nil {
			t.Fatalf("ForwardFn %v: %v", step, err)
		}
		_ = logits.Close()
	}
	// Simpan snapshot prefix [1 2 3], lalu lanjutkan stream A dengan token 4.
	prefixCache := generation.NewPrefixCache(generation.PrefixCacheConfig{MaxEntries: 4})
	defer prefixCache.Close()
	if err := prefixCache.Put([]int64{1, 2, 3}, cacheA); err != nil {
		t.Fatalf("PrefixCache.Put: %v", err)
	}
	logitsA, _, err := gen.ForwardFn(ctx, []int64{4}, cacheA)
	if err != nil {
		t.Fatalf("stream A decode: %v", err)
	}
	want := lastLogitsRow(t, logitsA)
	_ = logitsA.Close()

	seeded, n, ok := prefixCache.GetLongest([]int64{1, 2, 3, 4})
	if !ok || n != 3 {
		t.Fatalf("GetLongest: ok=%v n=%d, want hit n=3", ok, n)
	}
	defer seeded.Close()
	// Stream baru dari cache ter-seed: hanya token sisa 4 yang dikirim;
	// posisi absolut dan state direkonstruksi oleh ForwardFn.
	logitsB, _, err := gen.ForwardFn(ctx, []int64{4}, seeded)
	if err != nil {
		t.Fatalf("seeded stream decode: %v", err)
	}
	defer logitsB.Close()
	got := lastLogitsRow(t, logitsB)
	assertLogitsClose(t, "prefix-seeded decode vs stream A decode", got, want)
}

func TestGGUFIncrementalSeededCacheRejectedForFallbackModel(t *testing.T) {
	model := loadMinimalGGUFModelForKV(t)
	gen := newKVTestGenerator(t, model)
	defer gen.Close()
	ctx := context.Background()

	cache := generation.NewKVCache(1)
	defer cache.Close()
	logits, _, err := gen.ForwardFn(ctx, []int64{1, 2, 3}, cache)
	if err != nil {
		t.Fatalf("seed cache: %v", err)
	}
	_ = logits.Close()

	refGen := newKVTestGenerator(t, fullRecomputeOnlyModel{LoadedModel: model})
	if _, _, err := refGen.ForwardFn(ctx, []int64{4}, cache); !errors.Is(err, errs.ErrUnsupportedOperation) {
		t.Fatalf("fallback with seeded cache: got %v, want ErrUnsupportedOperation", err)
	}
}

func TestGGUFIncrementalStreamIsolationAndConcurrency(t *testing.T) {
	model := loadMinimalGGUFModelForKV(t)
	gen := newKVTestGenerator(t, model)
	defer gen.Close()
	prompt := []int64{2, 3, 1}

	sequential, err := gen.GenerateIDs(context.Background(), prompt)
	if err != nil {
		t.Fatalf("sequential GenerateIDs: %v", err)
	}

	// Dua goroutine pada generator yang sama: closure per stream terpisah.
	var wg sync.WaitGroup
	results := make([][]int64, 2)
	errsList := make([]error, 2)
	for i := range results {
		wg.Add(1)
		go func(idx int) {
			defer wg.Done()
			res, err := gen.GenerateIDs(context.Background(), prompt)
			if err != nil {
				errsList[idx] = err
				return
			}
			results[idx] = res.GeneratedIDs
		}(i)
	}
	wg.Wait()
	for i := range results {
		if errsList[i] != nil {
			t.Fatalf("concurrent GenerateIDs %d: %v", i, errsList[i])
		}
		if len(results[i]) != len(sequential.GeneratedIDs) {
			t.Fatalf("concurrent %d generated %v, want %v", i, results[i], sequential.GeneratedIDs)
		}
		for j := range sequential.GeneratedIDs {
			if results[i][j] != sequential.GeneratedIDs[j] {
				t.Fatalf("concurrent %d generated %v, want %v", i, results[i], sequential.GeneratedIDs)
			}
		}
	}
}

func TestGGUFIncrementalEOSStopAndCancellation(t *testing.T) {
	model := loadMinimalGGUFModelForKV(t)
	ctx := context.Background()
	prompt := []int64{1, 2, 3}

	probe := newKVTestGenerator(t, model)
	full, err := probe.GenerateIDs(ctx, prompt)
	if err != nil {
		t.Fatalf("probe GenerateIDs: %v", err)
	}
	if len(full.GeneratedIDs) == 0 {
		t.Fatal("probe generated no tokens")
	}
	eosGen, err := NewGGUFGenerator(model, nil, GGUFGeneratorOptions{
		Limits:       TextLimits{MaxBatchSize: 1, MaxPromptTokens: 8, MaxNewTokens: 4, MaxTotalTokens: 8},
		Sampling:     defaultSampling(),
		StopTokenIDs: []int64{full.GeneratedIDs[0]},
	})
	if err != nil {
		t.Fatalf("NewGGUFGenerator EOS: %v", err)
	}
	stopped, err := eosGen.GenerateIDs(ctx, prompt)
	if err != nil {
		t.Fatalf("EOS GenerateIDs: %v", err)
	}
	if len(stopped.GeneratedIDs) != 1 || stopped.GeneratedIDs[0] != full.GeneratedIDs[0] {
		t.Fatalf("EOS generated %v, want exactly [%d]", stopped.GeneratedIDs, full.GeneratedIDs[0])
	}

	cancelGen := newKVTestGenerator(t, model)
	cancelCtx, cancel := context.WithCancel(ctx)
	emit := func(r generation.GenerationResult) error {
		cancel()
		return nil
	}
	if _, err := cancelGen.GenerateStreamIDs(cancelCtx, prompt, emit); !errors.Is(err, context.Canceled) {
		t.Fatalf("cancelled stream: got %v, want context.Canceled", err)
	}
}

func TestGGUFIncrementalContextLimitMidStreamTransactional(t *testing.T) {
	model := loadMinimalGGUFModelForKV(t)
	gen := newKVTestGenerator(t, model)
	defer gen.Close()
	ctx := context.Background()
	cache := generation.NewKVCache(1)
	defer cache.Close()

	logits, _, err := gen.ForwardFn(ctx, []int64{1, 2, 3, 4, 5, 6}, cache)
	if err != nil {
		t.Fatalf("step to length 6: %v", err)
	}
	_ = logits.Close()
	// 6 + 3 = 9 melebihi konteks 8: harus ditolak tanpa memajukan state.
	if _, _, err := gen.ForwardFn(ctx, []int64{7, 0, 1}, cache); !errors.Is(err, errs.ErrResourceExhausted) {
		t.Fatalf("over-limit step: got %v, want ErrResourceExhausted", err)
	}
	// 6 + 2 = 8 masih sah dan membuktikan state tidak berubah oleh langkah gagal.
	logits, _, err = gen.ForwardFn(ctx, []int64{7, 0}, cache)
	if err != nil {
		t.Fatalf("step to length 8 after failed step: %v", err)
	}
	_ = logits.Close()
	entry := cache.Get(0)
	meta, err := entry.Key.Metadata()
	if err != nil {
		t.Fatalf("mirror Metadata: %v", err)
	}
	if dims := meta.Shape().Dims(); len(dims) != 3 || dims[1] != 8 {
		t.Fatalf("mirror seq = %v, want 8 tokens", dims)
	}
}
