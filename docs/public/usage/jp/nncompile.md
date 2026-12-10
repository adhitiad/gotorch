# `nncompile` パッケージ

> ステータス: `Implemented（実装済み）` · インポート: `github.com/adhitiad/gotorch/src/nncompile`

## 概要

`nncompile` は、明示的に選択した eager `nn` 演算のサブセットを、既存の compiler 実行パスで実行できる型付き compiler IR グラフへ lowering します。これは forward inference のみです。backward/training グラフはなく、eager 実行の自動キャプチャもなく、宣言されたマトリックス外の演算もありません。

現在サポートされる lowering: `Linear`（transpose + matmul + 任意の bias add 経由）、活性化 `ReLU`、`BiasAdd`、`Softmax`（最終軸）、および elementwise の `Add`/`Mul`、`MatMul`、`Relu`。パラメータはグラフ定数として（lowering 時点のスナップショット）lowering するか、実行ごとにマーク付きパラメータ入力として seed できます。サポート外の活性化とテンソルは lowering 時に明示的なエラーで拒否されます。動的形状はサポートされません。

## 使用法

```go
package main

import (
	"context"
	"fmt"

	"github.com/adhitiad/gotorch/src/compiler"
	"github.com/adhitiad/gotorch/src/dtype"
	"github.com/adhitiad/gotorch/src/nn"
	"github.com/adhitiad/gotorch/src/nncompile"
	"github.com/adhitiad/gotorch/src/tensor"
)

func main {
	layer, err := nn.NewLinear("fc", nn.LinearConfig{In: 3, Out: 2, DType: dtype.Float64, Bias: true})
	if err != nil {
	panic(err)
	}
	defer layer.Close

	b := nncompile.NewBuilder("fc")
	x := b.Input(dtype.Float64, []int64{2, 3})
	y := b.Linear(layer, x)
	b.Output(y)
	graph, err := b.Build
	if err != nil {
	panic(err)
	}

	xt, err := tensor.From([]float64{1, 2, 3, 4, 5, 6}, 2, 3)
	if err != nil {
	panic(err)
	}
	defer xt.Close
	outs, err := compiler.RunCPU(context.Background, graph, map[compiler.ValueID]any{x.ID: xt})
	if err != nil {
	panic(err)
	}
	for _, out := range outs {
	defer out.Close
	fmt.Println(out)
	}
}
```
