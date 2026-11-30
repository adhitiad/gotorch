# `compiler` パッケージ

> ステータス: `Implemented（実装済み）` · インポート: `github.com/adhitiad/gotorch/src/compiler` · フェーズ: P7

## 概要

`compiler` は型付き IR グラフを構築し、検証と dtype/shape の推論、定数畳み込み、デッドコード削除、合法な融合、実行とメモリの計画を行い、`ExecutionEngine` を通じて plan を実行します。

## 使い方

```go
package main

import (
	"context"
	"fmt"

	"github.com/adhitiad/gotorch/src/compiler"
	"github.com/adhitiad/gotorch/src/dtype"
)

func main() {
	graph := compiler.NewGraph("contoh")
	left, err := graph.AddValue(dtype.Float32, []int64{2, 2})
	if err != nil {
		panic(err)
	}
	right, err := graph.AddValue(dtype.Float32, []int64{2, 2})
	if err != nil {
		panic(err)
	}
	add, err := graph.AddNode(compiler.OpAdd, left, right)
	if err != nil {
		panic(err)
	}
	if _, err := graph.AddNode(compiler.OpOutput, add.Outputs[0]); err != nil {
		panic(err)
	}

	if err := graph.Validate(); err != nil {
		panic(err)
	}
	if err := compiler.AssignInferredOutputs(graph); err != nil {
		panic(err)
	}

	plan, err := compiler.NewExecutionPlan(graph, nil, 1)
	if err != nil {
		panic(err)
	}
	memoryPlan, err := compiler.NewMemoryPlan(graph, plan)
	if err != nil {
		panic(err)
	}
	fmt.Println(plan.Len(), memoryPlan.PeakBytes(), memoryPlan.MaxAllocators())

	results, err := compiler.InferGraph(graph)
	if err != nil {
		panic(err)
	}
	fmt.Println(len(results), graph.SortedNodeIDs())
	_ = context.Background()
}
```

## 契約

- `Graph` は DAG です。各 node と value は再利用されない安定した識別子を持ちます。
- `Validate()` は不正なグラフをセンチネル `errs.ErrGraphCycle`、`ErrNodeNotFound`、`ErrValueNotFound`、`ErrInvalidGraph` で拒否します。
- `AssignInferredOutputs` は演算規則に従って出力の dtype/shape を埋めます。`InferGraph` は value ごとの詳細を返します。
- `NewExecutionPlan` は不変で同時読み取りに対して安全なステップ列を生成します。`maxWorkers` は並列度を制限します。
- `ExecutionEngine.Run(ctx, results)` には、ステップを実際のテンソルストレージに結び付ける `Executor` が必要です。
- 融合は `CanFuse` / `CanFuseNode` が合法と判定した場合にのみ行われます。

## 制限

- `compiler` は `autograd` の代替ではありません。自動学習ではなく、明示的なグラフによる実行のパスです。
- `Executor` はカーネルの実装ではありません。`compute` と `memory` への統合ポイントです。

## 関連項目

- [アーキテクチャ](../../ARCHITECTURE.md)
- [`compute` パッケージ](compute.md) · [`memory` パッケージ](memory.md)
