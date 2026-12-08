package generation

import (
	"context"
	"testing"

	"github.com/adhitiad/gotorch/src/tensor"
)

func TestGeneratorChunkedPrefill(t *testing.T) {
	var calls [][]int64
	forward := func(ctx context.Context, inputIDs []int64, cache *KVCache) (*tensor.Tensor, *KVCache, error) {
		if cache == nil || cache.Layers() == 0 {
			cache = NewKVCache(1)
		}
		ids := append([]int64(nil), inputIDs...)
		calls = append(calls, ids)
		for _, id := range inputIDs {
			k := mustTensor(t, []float32{float32(id)}, 1, 1, 1)
			v := mustTensor(t, []float32{float32(id)}, 1, 1, 1)
			if err := cache.Append(0, k, v); err != nil {
				_ = k.Close()
				_ = v.Close()
				return nil, nil, err
			}
		}
		logits := mustTensor(t, []float32{-1, 1, -1}, 1, 1, 3)
		return logits, cache, nil
	}
	g := NewGenerator(forward, SamplingConfig{Temperature: 0, RepetitionPenalty: 1, Seed: 1})
	g.PrefillChunkSize = 2
	res, err := g.Generate(context.Background(), []int64{9, 8, 7, 6, 5}, StopOnMaxTokens(1))
	if err != nil {
		t.Fatalf("Generate: %v", err)
	}
	if len(res) != 1 || res[0].TokenID != 1 {
		t.Fatalf("res=%+v", res)
	}
	if len(calls) < 3 {
		t.Fatalf("expected chunked calls, got %v", calls)
	}
	if len(calls[0]) != 2 || calls[0][0] != 9 {
		t.Fatalf("first chunk=%v", calls[0])
	}
	if len(calls[1]) != 2 || calls[1][0] != 7 {
		t.Fatalf("second chunk=%v", calls[1])
	}
	if len(calls[2]) != 1 || calls[2][0] != 5 {
		t.Fatalf("last prefill chunk=%v", calls[2])
	}
}
