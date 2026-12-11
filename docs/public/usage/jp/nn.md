# `nn` パッケージ

> ステータス: `Implemented（実装済み）` · インポート: `github.com/adhitiad/gotorch/src/nn`

## 概要

`nn` はモジュール、パラメータ、バッファ、state dictionary、層（Linear、活性化、正規化、dropout、Conv2D/Pool2D）、微分可能操作（embedding、RoPE、attention）、損失（MSE、cross-entropy）を格納します。

## 使い方

```go
package main

import (
	"fmt"

	"github.com/adhitiad/gotorch/src/autograd"
	"github.com/adhitiad/gotorch/src/dtype"
	"github.com/adhitiad/gotorch/src/nn"
	"github.com/adhitiad/gotorch/src/tensor"
)

func main() {
	tape := autograd.NewTape()
	defer tape.Close()

	ctx, err := nn.NewContext(tape)
	if err != nil {
 panic(err)
	}
	if err := nn.RegisterOperations(tape); err != nil {
 panic(err)
	}

	fc, err := nn.NewLinear("fc", nn.LinearConfig{
 In: 2, Out: 1, DType: dtype.Float32, Bias: true, RNG: nn.NewRNG(7),
	})
	if err != nil {
 panic(err)
	}
	defer fc.Close()

	inputTensor, err := tensor.From([]float32{0.5, -0.5}, 1, 2)
	if err != nil {
 panic(err)
	}
	input, err := tape.NewVariable(inputTensor, false)
	if err != nil {
 panic(err)
	}

	output, err := fc.Forward(ctx, input)
	if err != nil {
 panic(err)
	}
	outTensor, err := output.Value()
	if err != nil {
 panic(err)
	}
	defer outTensor.Close()
	values, err := tensor.Read[float32](outTensor)
	if err != nil {
 panic(err)
	}
	fmt.Println(values)
}
```

## 契約

- `ModuleBase` はモジュールのツリーを形成します。`Parameters` と `Buffers` は順序付きの完全修飾名を返します。
- `Context` は 1 つの tape をパラメータごとの 1 つの葉 Variable に結び付けます。1 つの context は 1 回の forward/backward サイクルに使用します。
- `Parameter` と `Buffer` はモジュールが所有するテンソルを保持します。`Snapshot` はコピーを返し、`Update` は値をトランザクション的に置き換えます。
- `Train(bool)` はすべての子に伝播します。dropout は学習時に有効、評価時に無効です。
- `StateDictOf` はパラメータと永続バッファのコピーを取得します。`LoadStateDict` は名前と形状を検証してそれらを復元します。
- config を通じて `*rand.Rand` が注入された場合、初期化は決定論的になります。

- `PackedLinear` は float 重みをマテリアライズせずに packed GGML 重み行列を実行します（推論専用。packed 重みを介した勾配はありません）。

## 制限

- Conv2D/Pool2D は NCHW レイアウトのみです。Attention は加算マスクと安定化済み softmax を使用します。
- このパッケージには自動混合精度はありません。`training.PrecisionPolicy` と `quantization` を参照してください。

## 関連項目

- [Neural networks](../../api/NEURAL_NETWORKS.md)
- [`optim` パッケージ](optim.md) · [`transformer` パッケージ](transformer.md) · [`peft` パッケージ](peft.md)
