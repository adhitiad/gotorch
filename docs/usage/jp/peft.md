# `peft` パッケージ

> ステータス: `Implemented（実装済み）` · インポート: `github.com/adhitiad/gotorch/src/peft` · フェーズ: P5

## 概要

`peft` は名前に基づく freeze/unfreeze、学習可能パラメータの列挙、トランザクション的な merge/unmerge を備えた LoRA、アダプタ状態、および IA3、prompt tuning、prefix tuning のプロトタイプを提供します。

## 使い方

```go
package main

import (
	"fmt"
	"math/rand"

	"github.com/adhitiad/gotorch/src/dtype"
	"github.com/adhitiad/gotorch/src/nn"
	"github.com/adhitiad/gotorch/src/peft"
)

func main() {
	base, err := nn.NewLinear("base", nn.LinearConfig{
		In: 4, Out: 2, DType: dtype.Float32, Bias: true, RNG: nn.NewRNG(42),
	})
	if err != nil {
		panic(err)
	}
	defer base.Close()

	if err := peft.Freeze(base); err != nil {
		panic(err)
	}

	adapter, err := peft.NewAdapter("adapter")
	if err != nil {
		panic(err)
	}
	lora, err := adapter.WrapLinear("lora_fc", base, peft.LoRAConfig{
		Rank: 1, Alpha: 2.0, DType: dtype.Float32, RNG: rand.New(rand.NewSource(7)),
	})
	if err != nil {
		panic(err)
	}

	trainable, err := peft.TrainableParameters(adapter)
	if err != nil {
		panic(err)
	}
	fmt.Println("trainable:", len(trainable), "merged:", lora.IsMerged())

	state, err := adapter.MarshalState()
	if err != nil {
		panic(err)
	}
	fmt.Println("state bytes:", len(state))
}
```

## 契約

- `Freeze` / `Unfreeze` は省略可能な名前パターンを受け取ります。パターンがない場合はモジュール全体に適用されます。
- `TrainableParameters` は `RequiresGrad() == true` のパラメータのみを返します。
- `WrapLinear` は `peft.Projector` をラップします。ベースはアダプタの解除・結合後も使用できます。
- `Merge()` と `Unmerge()` はトランザクション的です。操作が失敗してもベースの重みは変化しません。
- `MarshalState` / `LoadState` はアダプタのパラメータを保存し、ベースの重みは保存しません。

## 制限

- IA3、prompt tuning、prefix tuning はそれぞれ独自の契約上の制限を持つプロトタイプです。テストや本番運用の面で LoRA と同等ではありません。
- LoRA は UI/CLI と自動連携していません。使用例は `cmd/lora` にあります。

## 関連項目

- [ADR P5 Context and PEFT](../../adr/0004-p5-context-and-peft-boundaries.md)
- [`nn` パッケージ](nn.md) · [`cmd/lora`](../../../cmd/lora/main.go)
