# `generation` パッケージ

> ステータス: `Implemented（実装済み）` · インポート: `github.com/adhitiad/gotorch/src/generation`

## 概要

`generation` はレイヤごとの KV キャッシュによる自己回帰デコーディング、サンプリング（greedy、top-k、top-p、ペナルティ）、組み合わせ可能な停止条件を提供します。`forwardFn` は呼び出し側が注入するため、このパッケージは特定のモデルアーキテクチャに依存しません。

## 使い方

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

## 契約

- `Generate` はトークンごとに `forwardFn` を 1 回呼び出します。`forwardFn` は logits と更新済みのキャッシュを返します。
- `KVCache` はレイヤごとに 1 つの `KVCacheEntry` を保持し、呼び出し側が所有するテンソルを借用します。不要になったら `Close` でキャッシュを閉じてください。
- `NewKVCacheWithBudget` を使用すると、保存される各レイヤエントリが key+value のバイト数を共有 `memory.Budget`（`MemoryKVCache`）に予約します。置換、eviction による縮小、`Reset`、`Close` により予約が解放または縮小されます。KV キャッシュメソッドには待機用の呼び出し側コンテキストがないため、queue ポリシーの予算は構築時に拒否されます。
- `Reset` はキャッシュを閉じずに内容を空にします。新しいプロンプト用にキャッシュを再利用できます。
- `Temperature <= 0` は greedy decoding を意味します。`TopK <= 0` と `TopP <= 0` は無効を意味します。
- `StopCondition` は各トークンの後に評価されます。`CompositeStopCondition` はいずれかの条件が true になった時点で停止します。

## 制限

- `forwardFn` が統合ポイントです。このパッケージはモデルの forward やトークナイザを実装しません。
- beam search、speculative decoding、外部 writer へのトークンのストリーミングはまだありません。
- 文字列トークンは `forwardFn` / 呼び出し側が提供する場合にのみ利用できます。ジェネレータは語彙を読み込みません。

## 関連項目

- [`inference` パッケージ](inference.md)
- [`transformer` パッケージ](transformer.md)
- [`tensor` パッケージ](tensor.md)
