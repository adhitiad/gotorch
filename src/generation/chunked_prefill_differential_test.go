package generation

import (
	"context"
	"testing"

	"github.com/adhitiad/gotorch/src/tensor"
)

func TestGeneratorChunkedPrefillMatchesReference(t *testing.T) {
	makeForward := func() func(context.Context, []int64, *KVCache) (*tensor.Tensor, *KVCache, error) {
		return func(ctx context.Context, inputIDs []int64, cache *KVCache) (*tensor.Tensor, *KVCache, error) {
			if cache == nil || cache.Layers() == 0 {
				cache = NewKVCache(1)
			}
			for _, id := range inputIDs {
				k := mustTensor(t, []float32{float32(id)}, 1, 1, 1)
				v := mustTensor(t, []float32{float32(id)}, 1, 1, 1)
				if err := cache.Append(0, k, v); err != nil {
					_ = k.Close()
					_ = v.Close()
					return nil, nil, err
				}
			}
			// deterministic logits favor token 1
			logits := mustTensor(t, []float32{-1, 1, -1}, 1, 1, 3)
			return logits, cache, nil
		}
	}
	prompt := []int64{9, 8, 7, 6, 5, 4}
	ref := NewGenerator(makeForward(), SamplingConfig{Temperature: 0, RepetitionPenalty: 1, Seed: 1})
	gotRef, err := ref.Generate(context.Background(), prompt, StopOnMaxTokens(4))
	if err != nil {
		t.Fatal(err)
	}
	chunked := NewGenerator(makeForward(), SamplingConfig{Temperature: 0, RepetitionPenalty: 1, Seed: 1})
	chunked.PrefillChunkSize = 2
	gotChunked, err := chunked.Generate(context.Background(), prompt, StopOnMaxTokens(4))
	if err != nil {
		t.Fatal(err)
	}
	if len(gotRef) != len(gotChunked) {
		t.Fatalf("len ref=%d chunked=%d", len(gotRef), len(gotChunked))
	}
	for i := range gotRef {
		if gotRef[i].TokenID != gotChunked[i].TokenID {
			t.Fatalf("token %d ref=%d chunked=%d", i, gotRef[i].TokenID, gotChunked[i].TokenID)
		}
	}
}
