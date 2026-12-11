# `nncompile` 包

> 状态：`Implemented（已实现）` · 导入路径：`github.com/adhitiad/gotorch/src/nncompile` · 迭代：neural networks

## 概述

`nncompile` 将显式选定的 eager `nn` 操作子集降低为可由已有 compiler 执行路径运行的类型化 compiler IR 图。它仅做前向推理：没有 backward/training 图，不自动捕获 eager 执行，也没有超出已声明矩阵的操作。

当前支持的 lowering：`Linear`（经 transpose + matmul + 可选 bias add）、`Conv2D`（经 `conv2d` IR op，若存在 bias 则另加 reshape 后的 bias add）、激活 `ReLU`/`Sigmoid`/`Tanh`（直接 IR op）、`SiLU`（`x*sigmoid(x)`）、`GELU` tanh 近似（组合公式）、eval 模式或概率为 0 的 `Dropout`（恒等）、`BiasAdd`、`Softmax`（最后一个轴），以及逐元素的 `Add`/`Mul`、`MatMul`、`Relu`、`Sigmoid`、`Tanh`、`Reshape` 和 `Transpose`。参数既可作为图常量降低（lowering 时快照），也可每次执行时以标记参数输入 seed。不支持的操作（如 erf 精确版 `GELU`、概率大于 0 的训练模式 `Dropout`）与张量会在 lowering 时以显式错误拒绝；动态 shape 不支持。Transformer 支持包括多头注意力（仅 MHA；带因果/填充掩码；无 RoPE/GQA）、`LayerNorm`/`RMSNorm`（组合式）、tanh GELU 的 `FeedForward`、`SwiGLU`、学习位置嵌入（表切片 + add），以及选定的一个块 `EncoderBlock`（注意力 + 残差 + norm + 前馈）。解码器块、完整模型、token 嵌入（gather）、RoPE 和 erf 精确版 GELU 不降低。

## 用法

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

func main() {
	layer, err := nn.NewLinear("fc", nn.LinearConfig{In: 3, Out: 2, DType: dtype.Float64, Bias: true})
	if err != nil {
	panic(err)
	}
	defer layer.Close()

	b := nncompile.NewBuilder("fc")
	x := b.Input(dtype.Float64, []int64{2, 3})
	y := b.Linear(layer, x)
	b.Output(y)
	graph, err := b.Build()
	if err != nil {
	panic(err)
	}

	xt, err := tensor.From([]float64{1, 2, 3, 4, 5, 6}, 2, 3)
	if err != nil {
	panic(err)
	}
	defer xt.Close()
	outs, err := compiler.RunCPU(context.Background(), graph, map[compiler.ValueID]any{x.ID: xt})
	if err != nil {
	panic(err)
	}
	for _, out := range outs {
	defer out.Close()
	fmt.Println(out)
	}
}
```
