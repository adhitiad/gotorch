# Paket `data`

> Status: `Implemented` · Import: `github.com/adhitiad/gotorch/src/data` · Fase: P6

## Ringkasan

`data` berisi kontrak `Sample`, `Dataset`, `Sampler`, `Batch`, transform, `DataLoader` dengan prefetch terbatas, cache LRU, sumber streaming JSONL/CSV, tokenizer (byte, BPE, WordPiece, Unigram), dan collator SFT/DPO.

## Pemakaian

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

## Kontrak

- `Sample` menyalin peta field saat konstruksi; `Value` mengembalikan nilai pinjaman dan `Clone` membuat salinan.
- `Dataset.At(ctx, i)` am untuk pembacaan bersamaan, mengembalikan `ctx.Err()` saat dibatalkan, dan error setelah `Close`.
- `RandomSampler` membangun satu permutasi dari seed eksplisit; tidak memakai RNG global.
- `Batcher` bersifat stateless: `KeepLast` menyimpan batch terakhir yang partial, `DropLast` membuangnya.
- `DataLoader` memakai jumlah worker dan kapasitas antrean tetap; `Close()` membatalkan dan menggabungkan semua goroutine.
- Tokenizer deterministik, mendukung `EncodeBatch`, special token, dan pembatalan konteks.

## Batasan

- `Source` hanya pembacaan berurutan; `NewSourceDataset` mematerialisasi dengan batas `maxSamples`.
- Parser aset tokenizer mendukung format yang dideklarasikan; fitur yang tidak didukung harus dilaporkan, bukan diturunkan diam-diam.

## Lihat juga

- [P6 Data Engine](../../P6_DATA_ENGINE.md)
- [`cmd/gotorch`](cmd-gotorch.md) · [Paket `training`](training.md)
