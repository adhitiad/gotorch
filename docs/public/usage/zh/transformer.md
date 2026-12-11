# `transformer` 包

> 状态：`Implemented（已实现）` · 导入路径：`github.com/adhitiad/gotorch/src/transformer` · 迭代：neural networks

## 概述

`transformer` 提供基于 `nn` 和 `autograd` 的 Transformer 架构原语：带 RoPE 表的 token embedding、MHA/GQA/MQA、feed-forward 与 SwiGLU，以及编码器-解码器块/栈。

## 用法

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

## 契约

- `KeyValueHeads == 1` 表示 MQA；`KeyValueHeads == QueryHeads` 表示 MHA；介于两者之间的值表示 GQA。
- `paddingMask` 包含需要忽略的 token 索引；mask 是加性的，softmax 已减去最大值。
- `Causal: true` 为解码器添加 causal mask。
- 所有模块遵循 `nn.Module` 契约：名称、参数、buffer、`Train(bool)` 和 `Close`。
- RNG 通过 config 注入，因此初始化可复现。

## 限制

- 这些是原语和块，不是带 tokenizer 或权重加载器的完整语言模型。
- 块内尚无 KV cache；解码缓存参见 `src/generation`。

## 参见

- [neural networks 神经网络](../../api/NEURAL_NETWORKS.md)
- [`nn` 包](nn.md) · [`generation` 包](generation.md) · [`peft` 包](peft.md)
