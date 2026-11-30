# `optim` パッケージ

> ステータス: `Implemented（実装済み）` · インポート: `github.com/adhitiad/gotorch/src/optim` · フェーズ: P5

## 概要

`optim` は SGD（momentum、Nesterov、結合型 weight decay）、Adam/AdamW（分離型 decay）、glob によるパラメータ選択、学習率スケジューラ、オプティマイザ状態のシリアライズを格納します。

## 使い方

```go
package main

import (
	"context"
	"fmt"

	"github.com/adhitiad/gotorch/src/autograd"
	"github.com/adhitiad/gotorch/src/nn"
	"github.com/adhitiad/gotorch/src/optim"
	"github.com/adhitiad/gotorch/src/tensor"
)

func main() {
	ctxBg := context.Background()
	tape := autograd.NewTape()
	defer tape.Close()
	ctx, err := nn.NewContext(tape)
	if err != nil {
		panic(err)
	}
	if err := nn.RegisterOperations(tape); err != nil {
		panic(err)
	}

	module, err := nn.NewModule("demo")
	if err != nil {
		panic(err)
	}
	defer module.Close()
	value, err := tensor.From([]float32{2}, 1)
	if err != nil {
		panic(err)
	}
	param, err := nn.NewParameter("w", value, true)
	if err != nil {
		panic(err)
	}
	defer param.Close()
	if err := module.RegisterParameter("w", param); err != nil {
		panic(err)
	}

	variable, err := ctx.Variable(param)
	if err != nil {
		panic(err)
	}
	loss, err := tape.Sum(variable)
	if err != nil {
		panic(err)
	}
	if err := tape.Backward(ctxBg, loss); err != nil {
		panic(err)
	}

	optimizer, err := optim.NewSGD(optim.SGDConfig{LearningRate: 0.01, Momentum: 0.9})
	if err != nil {
		panic(err)
	}
	defer optimizer.Close()

	params := optim.Parameters(module)
	if err := optimizer.Step(ctx, params); err != nil {
		panic(err)
	}
	state, err := optimizer.MarshalState(params)
	if err != nil {
		panic(err)
	}
	fmt.Println(optimizer.Name(), optimizer.LearningRate(), len(state))

	schedule, err := optim.CosineSchedule(0.01, 0.0001, 100)
	if err != nil {
		panic(err)
	}
	if err := schedule.Step(optimizer); err != nil {
		panic(err)
	}
	fmt.Println(schedule.LastLearningRate())
}
```

## 契約

- `Param` は `*nn.Parameter` とその完全な名前を対応付けます。`SelectParameters(module, "fc.*", "...")` は glob パターンを使用します。
- `Step(ctx, params)` は context にコミット済みの勾配を読み取ります。勾配は形状と dtype の不一致が存在してはなりません。
- オプティマイザ状態にはバージョンがあり、名前順に並べられます。`MarshalState` / `UnmarshalState` は同じパラメータ順を使用します。
- スケジューラは `Step` の後に学習率を変更します。`Reset()` は初期位置に戻します。

## 制限

- このパッケージには 8-bit オプティマイザはありません。実装は `quantization.Optim8State` にあります。
- SGD の weight decay は結合型 L2 です。AdamW は `AdamW: true` の場合に分離型 decay を使用します。

## 関連項目

- [`nn` パッケージ](nn.md) · [`training` パッケージ](training.md)
- [`quantization` パッケージ](quantization.md)
