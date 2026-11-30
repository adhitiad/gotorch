# `inference` パッケージ

> ステータス: `Implemented（実装済み）` · インポート: `github.com/adhitiad/gotorch/src/inference` · フェーズ: P8

## 概要

`inference` は有限の worker プールでリクエストを並行処理するためのセッションライフサイクルを提供します。単一リクエスト用の `Session` と、`BatchInferFunc` で結合されたリクエスト用の `BatchSession` があります。

## 使い方

```go
package main

import (
	"context"
	"errors"
	"fmt"

	"github.com/adhitiad/gotorch/src/inference"
)

func main() {
	ctx := context.Background()

	session, err := inference.NewSession(2, 4, func(ctx context.Context, input any) (any, error) {
		value, ok := input.(int)
		if !ok {
			return nil, errors.New("input bukan int")
		}
		return value * value, nil
	})
	if err != nil {
		panic(err)
	}
	if err := session.Start(ctx); err != nil {
		panic(err)
	}
	defer session.Close()

	results, err := session.Submit(ctx, 7)
	if err != nil {
		panic(err)
	}
	result := <-results
	fmt.Println(result.ID, result.Data, result.Err)
	fmt.Println(session.Status(), session.IsRunning(), session.Stats())

	if err := session.Stop(); err != nil {
		panic(err)
	}

	config := inference.DefaultBatchConfig()
	if err := config.Validate(); err != nil {
		panic(err)
	}
	batch, err := inference.NewBatchSession(config, func(ctx context.Context, requests []inference.BatchRequest) (inference.BatchResult, error) {
		return inference.BatchResult{}, nil
	})
	if err != nil {
		panic(err)
	}
	defer batch.Close()
	fmt.Println(batch.Status())
}
```

## 契約

- `NewSession(maxWorkers, maxQueue, infer)` は不正な worker 数やキュー容量を拒否します。
- `Start(ctx)` は `Submit` の前に呼ばなければなりません。`Stop()` と `Close()` は冪等です。
- `Submit` は結果チャネルを返します。呼び出し側はチャネルを読み取るか、`ctx` をキャンセルしなければなりません。
- `InferFunc` は固定の worker プール上で実行されます。関数からのエラーは panic ではなく `Result.Err` を通じて渡されます。
- `BatchSession` は `BatchConfig` に従って複数のリクエストを 1 回の `BatchInferFunc` 呼び出しにまとめます。

## 制限

- セッションはモデルを読み込まず、トークナイズも行いません。その両方は注入された `infer` / `batchInfer` の責任です。
- 結果チャネルは無制限にバッファリングされません。容量は `maxQueue` に従います。
- リクエストの優先度、リクエスト単位のタイムアウト、組み込みのレイテンシ指標はまだありません。

## 関連項目

- [`generation` パッケージ](generation.md)
- [`training` パッケージ](training.md)
- [`cmd/inference` の例](cmd-inference.md)
