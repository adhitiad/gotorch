# `scheduler` パッケージ

> ステータス: `Implemented（実装済み）` · インポート: `github.com/adhitiad/gotorch/src/scheduler` · フェーズ: P4

## 概要

スケジューラは、容量が固定された worker プールと有限のキューでタスクを実行します。`Submit`、`TrySubmit`、`SubmitWait`、`Future`、`ParallelFor` を提供し、キャンセルと panic の封じ込めに対応しています。

## 使い方

```go
package main

import (
	"context"
	"fmt"

	"github.com/adhitiad/gotorch/src/scheduler"
)

func main() {
	ctx := context.Background()
	config := scheduler.DefaultConfig()
	config.Workers = 2
	config.Queue = 8

	s, err := scheduler.New(config)
	if err != nil {
		panic(err)
	}
	defer s.Close(ctx)

	future, err := s.Submit(ctx, func(ctx context.Context) error {
		fmt.Println("tugas tunggal")
		return nil
	})
	if err != nil {
		panic(err)
	}
	if err := future.Wait(ctx); err != nil {
		panic(err)
	}

	err = s.ParallelFor(ctx, 10, 2, func(ctx context.Context, start, end int) error {
		fmt.Println("chunk", start, end)
		return nil
	})
	if err != nil {
		panic(err)
	}

	policy := s.Policy(4)
	fmt.Println(s.Workers(), policy.EffectiveBLASThreads(), s.Stats())
}
```

## 契約

- worker 数とキュー容量は常に有限です。`TrySubmit` は待機せずに `scheduler.ErrQueueFull` を返します。
- `Future.Wait(ctx)` は呼び出し側のキャンセルを尊重します。`Close(ctx)` は冪等であり、worker を停止します。
- panic したタスクは `PanicError` に変換され、worker を終了させません。複数の chunk からのエラーは結合されます。
- worker 内からの Submit や `ParallelFor` はインラインで実行され、飢餓やデッドロックを防ぎます。
- `Policy` は `min(BLASThreads, max(1, GOMAXPROCS/GoWorkers))` の式を使用し、`compute.ExecutionPolicy` と整合しています。

## 制限

- タスクの優先度、タスク単位の締切スケジューリング、GPU 実行はありません。
- `OnError` は観測用のフックです。実行の判断を変更するために使用しないでください。

## 関連項目

- [`compute` パッケージ](compute.md) · [`memory` パッケージ](memory.md)
- [メモリモデル](../../MEMORY_MODEL.md)
