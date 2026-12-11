# `nn` 包

> 状态：`Implemented（已实现）` · 导入路径：`github.com/adhitiad/gotorch/src/nn` · 迭代：neural networks

## 概述

`nn` 包含模块、参数、buffer、state dict、层（Linear、激活、norm、dropout、Conv2D/Pool2D）、微分算子（embedding、RoPE、attention）以及损失（MSE、cross-entropy）。

## 用法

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

## 契约

- `ModuleBase` 构成模块树；`Parameters` 和 `Buffers` 返回有序的 fully-qualified 名称。
- `Context` 将一个 tape 与每个参数对应的一个叶子 Variable 绑定。一个 context 用于一次 forward/backward 周期。
- `Parameter` 和 `Buffer` 保存模块拥有的张量；`Snapshot` 返回副本，`Update` 以事务方式替换值。
- `Train(bool)` 会传播到所有子模块；dropout 在训练时启用，在评估时禁用。
- `StateDictOf` 获取参数和持久 buffer 的副本；`LoadStateDict` 在校验名称/形状后恢复它们。
- 当通过 config 注入 `*rand.Rand` 时，初始化是确定性的。

- `PackedLinear` 无需物化 float 权重即可运行 packed GGML 权重矩阵（仅推理；梯度不流经 packed 权重）。

## 限制

- Conv2D/Pool2D 仅支持 NCHW 布局。attention 使用加性 mask 和已稳定化的 softmax。
- 本包没有自动混合精度；参见 `training.PrecisionPolicy` 和 `quantization`。

## 参见

- [neural networks 神经网络](../../api/NEURAL_NETWORKS.md)
- [`optim` 包](optim.md) · [`transformer` 包](transformer.md) · [`peft` 包](peft.md)
