# `data` パッケージ

> ステータス: `Implemented（実装済み）` · インポート: `github.com/adhitiad/gotorch/src/data` · フェーズ: P6

## 概要

`data` は `Sample`、`Dataset`、`Sampler`、`Batch` の契約、変換、有限の prefetch を持つ `DataLoader`、LRU キャッシュ、JSONL/CSV のストリーミングソース、トークナイザ（byte、BPE、WordPiece、Unigram）、SFT/DPO のコレータを格納します。

## 使い方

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

## 契約

- `Sample` は構築時にフィールドのマップをコピーします。`Value` は借用した値を返し、`Clone` はコピーを作成します。
- `Dataset.At(ctx, i)` は同時読み取りに対して安全です。キャンセル時は `ctx.Err()` を返し、`Close` 後はエラーを返します。
- `RandomSampler` は明示的なシードから 1 つの順列を構築します。グローバル RNG は使用しません。
- `Batcher` はステートレスです。`KeepLast` は不完全な最後のバッチを保持し、`DropLast` は破棄します。
- `DataLoader` は固定の worker 数とキュー容量を使用します。`Close()` はすべての goroutine をキャンセルして結合します。
- トークナイザは決定論的であり、`EncodeBatch`、特殊トークン、コンテキストのキャンセルをサポートします。

## 制限

- `Source` は順次読み取りのみです。`NewSourceDataset` は `maxSamples` の上限で材料化します。
- トークナイザのアセットパーサーは宣言された形式をサポートします。未サポートの機能は黙って推論せず、報告しなければなりません。

## 関連項目

- [P6 Data Engine](../../P6_DATA_ENGINE.md)
- [`cmd/gotorch`](cmd-gotorch.md) · [`training` パッケージ](training.md)
