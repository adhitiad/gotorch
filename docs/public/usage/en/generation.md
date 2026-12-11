# `generation` package

> Status: `Implemented` · Import: `github.com/adhitiad/gotorch/src/generation`

## Summary

`generation` provides autoregressive decoding with a per-layer KV cache, sampling (greedy, top-k, top-p, penalties), and composable stop conditions. `forwardFn` is injected by the caller, so the package does not depend on any particular model architecture.

`Generator.CachePolicy` controls per-request KV cache bounds (`Capacity`, `Eviction`). The default zero value is an unbounded cache with explicit reject semantics for normalized policy handling; set a positive `Capacity` to bound context growth. `CacheEvictionOldest` is only safe when the `forwardFn`/model uses `KVCache.PositionOffset()` for absolute positions.

## Usage

```go
package main

import (
	"context"
	"fmt"

	"github.com/adhitiad/gotorch/src/generation"
	"github.com/adhitiad/gotorch/src/tensor"
)

func main() {
	ctx := context.Background()
	config := generation.DefaultSamplingConfig()
	config.Temperature = 0.7
	config.TopK = 4
	config.Seed = 7
	if err := config.Validate; err != nil {
 panic(err)
	}

	cache := generation.NewKVCache(2)
	defer cache.Close()

	generator := generation.NewGenerator(
 func(ctx context.Context, inputIDs []int64, c *generation.KVCache) (*tensor.Tensor, *generation.KVCache, error) {
 logits, err := tensor.From([]float32{0.1, 0.6, 0.3}, 1, 3)
 if err != nil {
 return nil, nil, err
 }
 return logits, c, nil
 },
 config,
	)

	stop := generation.CompositeStopCondition(
 generation.StopOnMaxTokens(5),
 generation.StopOnToken(2),
	)
	results, err := generator.Generate(ctx, []int64{0}, stop)
	if err != nil {
 panic(err)
	}
	for _, result := range results {
 fmt.Println(result.TokenID, result.Token, result.LogProb)
	}
	fmt.Println("cache entries:", cache.Len()) // 0 karena forwardFn contoh tidak mengisi cache
}
```

## Contracts

- `Generate` calls `forwardFn` once per token; `forwardFn` returns logits and the updated cache.
- `KVCache` stores one `KVCacheEntry` per layer and borrows tensors owned by the caller; close the cache with `Close` when done.
- With `NewKVCacheWithBudget`, each stored layer entry reserves its key+value bytes on the shared `memory.Budget` (`MemoryKVCache`); replacements, eviction shrink, `Reset`, and `Close` release or shrink reservations. Queue-policy budgets are rejected at construction because KV cache methods have no caller context to wait on.
- `Reset` empties the cache contents without closing it; the cache can be reused for a new prompt.
- `Temperature <= 0` means greedy decoding. `TopK <= 0` and `TopP <= 0` mean disabled.
- `StopCondition` is evaluated after every token; `CompositeStopCondition` stops when any condition is true.

## Limitations

- `forwardFn` is the integration point; this package implements neither model forward passes nor a tokenizer.
- No beam search, speculative decoding, or token streaming to an external writer yet.
- Token strings are available only if `forwardFn`/the caller provides them; the generator does not load a vocabulary.

## See also

- [`inference` package](inference.md)
- [`transformer` package](transformer.md)
- [`tensor` package](tensor.md)
