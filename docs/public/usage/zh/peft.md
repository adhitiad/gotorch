# `peft` 包

> 状态：`Implemented（已实现）` · 导入路径：`github.com/adhitiad/gotorch/src/peft` · 迭代：neural networks

## 概述

`peft` 提供基于名称的 freeze/unfreeze、可训练参数枚举、带事务性 merge/unmerge 的 LoRA、adapter state，以及 IA3、prompt tuning 和 prefix tuning 的原型。

## 用法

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

## 契约

- `Freeze`/`Unfreeze` 接受可选的名称模式；不带模式时作用于整个模块。
- `TrainableParameters` 只返回 `RequiresGrad == true` 的参数。
- `WrapLinear` 包装 `peft.Projector`；adapter 卸载/合并后基础层仍可使用。
- `Merge` 和 `Unmerge` 是事务性的：操作失败时基础权重不变。
- `MarshalState`/`LoadState` 保存的是 adapter 参数，而不是基础权重。
- `SetEnabled(false)` 使前向只返回基础输出；`SaveAdapterFile`/`LoadAdapterFile` 用版本化 manifest（基础模型 ID/修订、架构、目标、摘要）独立保存 adapter，并在任何变更前拒绝不兼容的修订或配置；模型级训练使用 `training.NewLoadedModelRecipeWithAdapter`。

## 限制

- IA3、prompt tuning 和 prefix tuning 是原型，有各自的契约限制；在测试完备性上尚未达到 LoRA 水平。
- `cmd/lora` 仍只是最小的单 Linear 示例；合格的模型级路径是上述 recipe API（TASK_32 llama 系列 float32 的 query+value attention），QLoRA 训练未在此集成。

## 参见

- [Context and PEFT decision](../../adr/0004-context-and-peft-boundaries.md)
- [`nn` 包](nn.md) · [`cmd/lora`](../../../../cmd/lora/main.go)
