# `transformer` パッケージ

> ステータス: `Implemented（実装済み）` · インポート: `github.com/adhitiad/gotorch/src/transformer`

## 概要

`transformer` は `nn` と `autograd` に基づく Transformer アーキテクチャのプリミティブを提供します。テーブル RoPE を備えたトークン埋め込み、MHA/GQA/MQA、feed-forward と SwiGLU、エンコーダ・デコーダのブロック/スタックが含まれます。

## 使い方

```go
package main

import (
	"fmt"

	"github.com/adhitiad/gotorch/src/autograd"
	"github.com/adhitiad/gotorch/src/dtype"
	"github.com/adhitiad/gotorch/src/nn"
	"github.com/adhitiad/gotorch/src/tensor"
	"github.com/adhitiad/gotorch/src/transformer"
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

	rng := nn.NewRNG(11)
	embedding, err := transformer.NewTokenEmbedding("tokens", 16, 8, dtype.Float32, rng, false)
	if err != nil {
 panic(err)
	}
	defer embedding.Close()

	attention, err := transformer.NewMultiHeadAttention("attn", transformer.AttentionConfig{
 ModelDim: 8, QueryHeads: 2, KeyValueHeads: 1, HeadDim: 4,
 Causal: true, DType: dtype.Float32, RNG: rng,
	})
	if err != nil {
 panic(err)
	}
	defer attention.Close()

	tokenTensor, err := tensor.From([]int64{1, 2}, 1, 2)
	if err != nil {
 panic(err)
	}
	tokens, err := tape.NewVariable(tokenTensor, false)
	if err != nil {
 panic(err)
	}
	hidden, err := embedding.Forward(ctx, tokens)
	if err != nil {
 panic(err)
	}
	output, err := attention.Forward(ctx, hidden, hidden, hidden, nil)
	if err != nil {
 panic(err)
	}
	result, err := output.Value()
	if err != nil {
 panic(err)
	}
	defer result.Close()
	metadata, err := result.Metadata()
	if err != nil {
		panic(err)
	}
	fmt.Println(metadata)
}
```

## 契約

- `KeyValueHeads == 1` は MQA、`KeyValueHeads == QueryHeads` は MHA を意味し、その間の値は GQA を意味します。
- `paddingMask` には無視すべきトークンのインデックスが入ります。マスクは加算型であり、softmax は最大値を減算済みです。
- `Causal: true` はデコーダ用の因果マスクを追加します。
- すべてのモジュールは `nn.Module` の契約に従います: 名前、パラメータ、バッファ、`Train(bool)`、`Close`。
- RNG は config を通じて注入されるため、初期化を再現できます。

## 制限

- これらはプリミティブとブロックであり、トークナイザや重みローダーを備えた完全な言語モデルではありません。
- ブロック内に KV キャッシュはまだありません。デコーディング用のキャッシュは `src/generation` を参照してください。

## 関連項目

- [Neural networks](../../api/NEURAL_NETWORKS.md)
- [`nn` パッケージ](nn.md) · [`generation` パッケージ](generation.md) · [`peft` パッケージ](peft.md)
