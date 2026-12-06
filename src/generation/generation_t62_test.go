package generation

import (
	"context"
	"errors"
	"math"
	"math/rand"
	"testing"

	"github.com/adhitiad/gotorch/src/dtype"
	"github.com/adhitiad/gotorch/src/errs"
	"github.com/adhitiad/gotorch/src/tensor"
)

func f32Tensor(t *testing.T, dims []int64, values []float32) *tensor.Tensor {
	t.Helper()
	tt, err := tensor.NewTensor(dtype.Float32, dims...)
	if err != nil {
		t.Fatalf("NewTensor: %v", err)
	}
	if err := tensor.Write(tt, values); err != nil {
		_ = tt.Close()
		t.Fatalf("Write: %v", err)
	}
	return tt
}

func TestSampleLogitsGreedyIgnoresSeed(t *testing.T) {
	values := []float64{-1, 3, 0.5, 2}
	cfg := SamplingConfig{Temperature: 0, RepetitionPenalty: 1}
	for _, seed := range []int64{1, 999} {
		id, logProb, err := sampleLogits(values, cfg, rand.New(rand.NewSource(seed)))
		if err != nil {
			t.Fatalf("sampleLogits: %v", err)
		}
		if id != 1 {
			t.Fatalf("greedy seed %d: got token %d want argmax 1", seed, id)
		}
		_, wantLogProbs := softmaxLogProbs(values)
		if math.Abs(logProb-wantLogProbs[1]) > 1e-12 {
			t.Fatalf("greedy logProb %v want %v", logProb, wantLogProbs[1])
		}
	}
}

func TestTopPAndTopKExactness(t *testing.T) {
	// Top-p: massa [0.5, 0.3, 0.2]; ambang 0.7 mempertahankan tepat dua token pertama.
	values := []float64{math.Log(0.5), math.Log(0.3), math.Log(0.2)}
	applyTopP(values, 0.7)
	if math.IsInf(values[0], -1) || math.IsInf(values[1], -1) {
		t.Fatalf("top-p must keep first two tokens: %v", values)
	}
	if !math.IsInf(values[2], -1) {
		t.Fatalf("top-p must mask third token: %v", values)
	}

	// Top-k exact dengan tie: nilai seri dipotong oleh indeks, tepat 2 tersisa.
	tied := []float64{1, 1, 1, 0}
	applyTopK(tied, 2)
	kept := 0
	for i, v := range tied {
		if !math.IsInf(v, -1) {
			kept++
			if i > 1 {
				t.Fatalf("top-k tie-break must keep lowest indices, kept index %d", i)
			}
		}
	}
	if kept != 2 {
		t.Fatalf("top-k kept %d tokens, want exactly 2: %v", kept, tied)
	}
}

func TestGeneratorGuardsAndStreaming(t *testing.T) {
	ctx := context.Background()
	gen := NewGenerator(mockForward, DefaultSamplingConfig())
	if _, err := gen.Generate(ctx, []int64{1}, nil); err == nil {
		t.Fatal("nil stop condition must be rejected, not panic")
	}
	badCfg := DefaultSamplingConfig()
	badCfg.Temperature = -1
	badGen := NewGenerator(mockForward, badCfg)
	if _, err := badGen.Generate(ctx, []int64{1}, StopOnMaxTokens(1)); err == nil {
		t.Fatal("invalid sampling config must be rejected at Generate")
	}
	negMax := NewGenerator(mockForward, DefaultSamplingConfig())
	negMax.MaxNewTokens = -1
	if _, err := negMax.Generate(ctx, []int64{1}, StopOnMaxTokens(1)); err == nil {
		t.Fatal("negative MaxNewTokens must be rejected")
	}

	// Streaming: emit menerima tiap token; MaxNewTokens membatasi walau stop longgar.
	streamGen := NewGenerator(mockForward, SamplingConfig{Temperature: 0, RepetitionPenalty: 1, Seed: 42})
	streamGen.MaxNewTokens = 3
	var emitted []int64
	results, err := streamGen.GenerateStream(ctx, []int64{1, 2, 3}, StopOnMaxTokens(100), func(r GenerationResult) error {
		emitted = append(emitted, r.TokenID)
		return nil
	})
	if err != nil {
		t.Fatalf("GenerateStream: %v", err)
	}
	if len(results) != 3 || len(emitted) != 3 {
		t.Fatalf("stream results=%d emitted=%d, want 3/3", len(results), len(emitted))
	}
	for i := range results {
		if results[i].TokenID != emitted[i] {
			t.Fatalf("emit order mismatch at %d: %d vs %d", i, results[i].TokenID, emitted[i])
		}
	}

	// Error emit menghentikan generation.
	errEmit := errors.New("emit boom")
	failGen := NewGenerator(mockForward, SamplingConfig{Temperature: 0, RepetitionPenalty: 1, Seed: 42})
	calls := 0
	if _, err := failGen.GenerateStream(ctx, []int64{1}, StopOnMaxTokens(10), func(GenerationResult) error {
		calls++
		if calls == 2 {
			return errEmit
		}
		return nil
	}); !errors.Is(err, errEmit) {
		t.Fatalf("emit error must abort and wrap, got %v", err)
	}
}

func TestKVCacheBoundedAppendAndSlice(t *testing.T) {
	cache := NewKVCacheWithCapacity(1, 4)
	defer cache.Close()
	if err := cache.Append(0, f32Tensor(t, []int64{1, 3, 2}, []float32{1, 2, 3, 4, 5, 6}), f32Tensor(t, []int64{1, 3, 2}, []float32{10, 20, 30, 40, 50, 60})); err != nil {
		t.Fatalf("Append first: %v", err)
	}
	// Append melampaui kapasitas ditolak dan isi lama utuh.
	big := f32Tensor(t, []int64{1, 2, 2}, []float32{7, 8, 9, 10})
	if err := cache.Append(0, big, f32Tensor(t, []int64{1, 2, 2}, []float32{70, 80, 90, 100})); err == nil {
		t.Fatal("append beyond capacity must fail")
	}
	_ = big.Close()
	if n, err := cache.LenAt(0); err != nil || n != 3 {
		t.Fatalf("LenAt after rejected append = %d err=%v, want 3", n, err)
	}
	// Append yang muat berhasil.
	if err := cache.Append(0, f32Tensor(t, []int64{1, 1, 2}, []float32{7, 8}), f32Tensor(t, []int64{1, 1, 2}, []float32{70, 80})); err != nil {
		t.Fatalf("Append fitting: %v", err)
	}
	if n, _ := cache.LenAt(0); n != 4 {
		t.Fatalf("LenAt = %d, want 4", n)
	}
	all, err := tensor.Read[float32](cache.Get(0).Key)
	if err != nil {
		t.Fatal(err)
	}
	wantAll := []float32{1, 2, 3, 4, 5, 6, 7, 8}
	for i := range wantAll {
		if all[i] != wantAll[i] {
			t.Fatalf("appended key[%d] = %v want %v (all=%v)", i, all[i], wantAll[i], all)
		}
	}
	// SliceRange mengembalikan salinan irisan yang benar.
	sliced, err := cache.SliceRange(0, 1, 3)
	if err != nil {
		t.Fatalf("SliceRange: %v", err)
	}
	defer sliced.Key.Close()
	defer sliced.Value.Close()
	slicedVals, err := tensor.Read[float32](sliced.Key)
	if err != nil {
		t.Fatal(err)
	}
	wantSlice := []float32{3, 4, 5, 6}
	for i := range wantSlice {
		if slicedVals[i] != wantSlice[i] {
			t.Fatalf("slice[%d] = %v want %v", i, slicedVals[i], wantSlice[i])
		}
	}
	if _, err := cache.SliceRange(0, 3, 9); err == nil {
		t.Fatal("slice out of range must fail")
	}
	// TrySet dengan tensor melebihi kapasitas ditolak.
	if err := cache.TrySet(0, f32Tensor(t, []int64{1, 5, 2}, make([]float32, 10)), f32Tensor(t, []int64{1, 5, 2}, make([]float32, 10))); err == nil {
		t.Fatal("TrySet beyond capacity must fail")
	}
}

// fakeLM adalah model mainan deterministik untuk paritas cache/no-cache:
// logits token berikutnya = emb[token] @ W2 + bias + suku posisi.
type fakeLM struct {
	emb  [][]float64
	w2   [][]float64
	bias []float64
}

func newFakeLM() *fakeLM {
	rng := rand.New(rand.NewSource(99))
	vocab, dim := 9, 4
	emb := make([][]float64, vocab)
	for i := range emb {
		emb[i] = make([]float64, dim)
		for j := range emb[i] {
			emb[i][j] = rng.NormFloat64()
		}
	}
	w2 := make([][]float64, dim)
	for i := range w2 {
		w2[i] = make([]float64, vocab)
		for j := range w2[i] {
			w2[i][j] = rng.NormFloat64()
		}
	}
	bias := make([]float64, vocab)
	for i := range bias {
		bias[i] = rng.NormFloat64() * 0.1
	}
	return &fakeLM{emb: emb, w2: w2, bias: bias}
}

func (m *fakeLM) logitsFor(tokenID int64, position int64) (*tensor.Tensor, error) {
	vocab := len(m.bias)
	values := make([]float32, vocab)
	for j := 0; j < vocab; j++ {
		sum := m.bias[j] + 0.01*float64(position)*float64(j%3)
		for d := range m.emb[tokenID] {
			sum += m.emb[tokenID][d] * m.w2[d][j]
		}
		values[j] = float32(sum)
	}
	out, err := tensor.NewTensor(dtype.Float32, 1, 1, int64(vocab))
	if err != nil {
		return nil, err
	}
	if err := tensor.Write(out, values); err != nil {
		_ = out.Close()
		return nil, err
	}
	return out, nil
}

func (m *fakeLM) fullForward(history *[]int64) func(context.Context, []int64, *KVCache) (*tensor.Tensor, *KVCache, error) {
	return func(_ context.Context, inputIDs []int64, cache *KVCache) (*tensor.Tensor, *KVCache, error) {
		*history = append(*history, inputIDs...)
		pos := int64(len(*history) - 1)
		logits, err := m.logitsFor(inputIDs[len(inputIDs)-1], pos)
		if err != nil {
			return nil, nil, err
		}
		return logits, cache, nil
	}
}

func (m *fakeLM) cacheForward(capacity int64) func(context.Context, []int64, *KVCache) (*tensor.Tensor, *KVCache, error) {
	return func(_ context.Context, inputIDs []int64, cache *KVCache) (*tensor.Tensor, *KVCache, error) {
		if cache == nil || cache.Layers() == 0 {
			cache = NewKVCacheWithCapacity(1, capacity)
		}
		for _, id := range inputIDs {
			row := make([]float32, len(m.emb[id]))
			for i, v := range m.emb[id] {
				row[i] = float32(v)
			}
			kt, err := tensor.NewTensor(dtype.Float32, 1, 1, int64(len(row)))
			if err != nil {
				return nil, nil, err
			}
			if err := tensor.Write(kt, row); err != nil {
				_ = kt.Close()
				return nil, nil, err
			}
			vt, err := tensor.NewTensor(dtype.Float32, 1, 1, int64(len(row)))
			if err != nil {
				_ = kt.Close()
				return nil, nil, err
			}
			if err := tensor.Write(vt, row); err != nil {
				_ = kt.Close()
				_ = vt.Close()
				return nil, nil, err
			}
			if err := cache.Append(0, kt, vt); err != nil {
				return nil, nil, err
			}
		}
		pos, err := cache.LenAt(0)
		if err != nil {
			return nil, nil, err
		}
		logits, err := m.logitsFor(inputIDs[len(inputIDs)-1], pos-1)
		if err != nil {
			return nil, nil, err
		}
		return logits, cache, nil
	}
}

func sameTokens(a, b []GenerationResult) bool {
	if len(a) != len(b) {
		return false
	}
	for i := range a {
		if a[i].TokenID != b[i].TokenID {
			return false
		}
	}
	return true
}

func TestCacheNoCacheParityGreedyAndSampled(t *testing.T) {
	lm := newFakeLM()
	prompt := []int64{1, 4, 2}

	var history []int64
	fullGen := NewGenerator(lm.fullForward(&history), SamplingConfig{Temperature: 0, RepetitionPenalty: 1, Seed: 42})
	fullOut, err := fullGen.Generate(context.Background(), prompt, StopOnMaxTokens(12))
	if err != nil {
		t.Fatalf("full greedy: %v", err)
	}
	cacheGen := NewGenerator(lm.cacheForward(64), SamplingConfig{Temperature: 0, RepetitionPenalty: 1, Seed: 42})
	cacheOut, err := cacheGen.Generate(context.Background(), prompt, StopOnMaxTokens(12))
	if err != nil {
		t.Fatalf("cache greedy: %v", err)
	}
	if !sameTokens(fullOut, cacheOut) {
		t.Fatalf("greedy parity mismatch:\nfull=%v\ncache=%v", tokenIDs(fullOut), tokenIDs(cacheOut))
	}

	// Paritas sampling: seed sama + logits sama per langkah => urutan sama.
	var history2 []int64
	fullGen2 := NewGenerator(lm.fullForward(&history2), SamplingConfig{Temperature: 0.8, RepetitionPenalty: 1.1, Seed: 123})
	fullOut2, err := fullGen2.Generate(context.Background(), prompt, StopOnMaxTokens(10))
	if err != nil {
		t.Fatalf("full sampled: %v", err)
	}
	cacheGen2 := NewGenerator(lm.cacheForward(64), SamplingConfig{Temperature: 0.8, RepetitionPenalty: 1.1, Seed: 123})
	cacheOut2, err := cacheGen2.Generate(context.Background(), prompt, StopOnMaxTokens(10))
	if err != nil {
		t.Fatalf("cache sampled: %v", err)
	}
	if !sameTokens(fullOut2, cacheOut2) {
		t.Fatalf("sampled parity mismatch:\nfull=%v\ncache=%v", tokenIDs(fullOut2), tokenIDs(cacheOut2))
	}
}

func tokenIDs(results []GenerationResult) []int64 {
	ids := make([]int64, len(results))
	for i, r := range results {
		ids[i] = r.TokenID
	}
	return ids
}

func TestGeneratorCacheCapacityLongContext(t *testing.T) {
	lm := newFakeLM()
	gen := NewGenerator(lm.cacheForward(8), SamplingConfig{Temperature: 0, RepetitionPenalty: 1, Seed: 42})
	// Prompt 6 token + 6 generasi melebihi kapasitas cache 8.
	_, err := gen.Generate(context.Background(), []int64{1, 2, 3, 4, 5, 6}, StopOnMaxTokens(6))
	if err == nil {
		t.Fatal("exceeding cache capacity must fail generation")
	}
	if !errors.Is(err, errs.ErrInvalidState) {
		t.Fatalf("capacity failure must surface wrapped as ErrInvalidState, got %v", err)
	}
}
