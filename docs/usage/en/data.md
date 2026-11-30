# `data` package

> Status: `Implemented` · Import: `github.com/adhitiad/gotorch/src/data` · Phase: P6

## Summary

`data` contains the `Sample`, `Dataset`, `Sampler`, `Batch` contracts, transforms, a `DataLoader` with bounded prefetch, an LRU cache, streaming JSONL/CSV sources, tokenizers (byte, BPE, WordPiece, Unigram), and SFT/DPO collators.

## Usage

```go
package main

import (
	"context"
	"errors"
	"fmt"
	"io"

	"github.com/adhitiad/gotorch/src/data"
)

func main() {
	ctx := context.Background()

	a, err := data.NewSample(map[string]any{"text": "halo", "label": int64(1)})
	if err != nil {
		panic(err)
	}
	b, err := data.NewSample(map[string]any{"text": "dunia", "label": int64(0)})
	if err != nil {
		panic(err)
	}

	source := data.NewSliceSource([]data.Sample{a, b})
	dataset, err := data.NewSourceDataset(ctx, source, 2)
	if err != nil {
		panic(err)
	}
	defer dataset.Close()

	sampler, err := data.NewSequentialSampler(dataset.Len())
	if err != nil {
		panic(err)
	}
	batcher, err := data.NewBatcher(2, data.KeepLast, data.DefaultCollate)
	if err != nil {
		panic(err)
	}
	loader, err := data.NewDataLoader(batcher, dataset, sampler, 2, 4)
	if err != nil {
		panic(err)
	}

	iterator, err := loader.Iterate(ctx)
	if err != nil {
		panic(err)
	}
	defer iterator.Close()

	for {
		batch, err := iterator.Next(ctx)
		if errors.Is(err, io.EOF) {
			break
		}
		if err != nil {
			panic(err)
		}
		fmt.Println(batch.Len(), batch.Indices())
	}
}
```

## Contracts

- `Sample` copies the field map at construction; `Value` returns a borrowed value and `Clone` makes a copy.
- `Dataset.At(ctx, i)` is safe for concurrent reads, returns `ctx.Err()` when canceled, and returns an error after `Close`.
- `RandomSampler` builds one permutation from an explicit seed; it does not use a global RNG.
- `Batcher` is stateless: `KeepLast` keeps the final partial batch, `DropLast` discards it.
- `DataLoader` uses a fixed number of workers and queue capacity; `Close()` cancels and joins all goroutines.
- Tokenizers are deterministic and support `EncodeBatch`, special tokens, and context cancellation.

## Limitations

- `Source` supports sequential reads only; `NewSourceDataset` materializes with a `maxSamples` bound.
- Tokenizer asset parsers support the declared formats; unsupported features must be reported, not silently inferred.

## See also

- [P6 Data Engine](../../P6_DATA_ENGINE.md)
- [`cmd/gotorch`](cmd-gotorch.md) · [`training` package](training.md)
