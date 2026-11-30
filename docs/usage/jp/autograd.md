# `autograd` パッケージ

> ステータス: `Implemented（実装済み）` · インポート: `github.com/adhitiad/gotorch/src/autograd` · フェーズ: P2

## 概要

`Tape` は append-only の reverse-mode グラフを記録します。`Variable` は値と `requiresGrad` 状態を保持するハンドルです。利用可能な組み込み演算: float32/float64 に対する `Add`、`Mul`、`Sum`、および JVP と有限差分チェッカー。

## 使い方

```go
package main

import (
	"context"
	"fmt"

	"github.com/adhitiad/gotorch/src/autograd"
	"github.com/adhitiad/gotorch/src/tensor"
)

func main() {
	input, err := tensor.From([]float64{1, 2, 3}, 3)
	if err != nil {
		panic(err)
	}
	defer input.Close()

	tape := autograd.NewTape()
	defer tape.Close()

	x, err := tape.NewVariable(input, true)
	if err != nil {
		panic(err)
	}
	squared, err := tape.Mul(x, x)
	if err != nil {
		panic(err)
	}
	shifted, err := tape.Add(squared, x)
	if err != nil {
		panic(err)
	}
	loss, err := tape.Sum(shifted)
	if err != nil {
		panic(err)
	}
	if err := tape.Backward(context.Background(), loss); err != nil {
		panic(err)
	}

	grad, err := x.Grad()
	if err != nil {
		panic(err)
	}
	defer grad.Close()
	values, err := tensor.Read[float64](grad)
	if err != nil {
		panic(err)
	}
	fmt.Println(values) // [3 5 7]
}
```

## 契約

- `NewVariable` は入力テンソルをコピーします。元のテンソルを閉じてもグラフ内の値は破損しません。
- `Value()` と `Grad()` は呼び出し側が所有する新しいテンソルのコピーを返します。
- `Backward(ctx, target)` は target に ones をシードとして与えます。`BackwardWithGradient(ctx, target, seed)` は明示的なシードを使用し、その形状は正確に一致しなければなりません。
- 勾配は `Backward` の呼び出しをまたって蓄積されます。`ZeroGrad()` はすべての勾配を消去し、`ZeroGrad(v...)` は指定したものだけを消去します。
- 勾配のコミットはトランザクション的です。キャンセルや VJP エラーが発生しても、既存の勾配は変更されません。
- 1 つの tape で同時に実行できる `Backward` / `JVP` は 1 つだけです。異なる tape は並列に実行できます。
- `RegisterOperation` は tape 単位であり、`Backward` が必要です。`Forward` は JVP 用に省略可能です。

## 制限

- 勾配を持てるのは float32/float64 のみです。Add/Mul は同一の形状を必要とし、Sum はすべての要素をスカラーに還元します。
- 勾配の broadcast、matmul、畳み込み、高階微分、活性化のチェックポイントはまだありません。

## 関連項目

- [Autograd API](../../AUTOGRAD_API.md)
- [`nn` パッケージ](nn.md) · [`tensor` パッケージ](tensor.md)
