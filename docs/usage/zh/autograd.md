# `autograd` 包

> 状态：`Implemented（已实现）` · 导入路径：`github.com/adhitiad/gotorch/src/autograd` · 阶段：P2

## 概述

`Tape` 记录仅可追加的反向模式计算图。`Variable` 是承载值及其 `requiresGrad` 状态的句柄。内置可用的算子有：适用于 float32/float64 的 `Add`、`Mul`、`Sum`，以及 JVP 和有限差分检查器。

## 用法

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

## 契约

- `NewVariable` 会复制输入的张量；关闭原始张量不会破坏计算图中的值。
- `Value()` 和 `Grad()` 返回新的张量副本，所有权归调用方。
- `Backward(ctx, target)` 用全 1 作为种子填充目标；`BackwardWithGradient(ctx, target, seed)` 使用显式种子，其形状必须完全一致。
- 梯度在多次 `Backward` 调用之间累加。`ZeroGrad()` 清除所有梯度；`ZeroGrad(v...)` 只清除指定的梯度。
- 梯度提交是事务性的：取消或 VJP 出错不会修改已有梯度。
- 同一个 tape 同一时刻只能执行一个 `Backward`/`JVP`。不同 tape 可以并行运行。
- `RegisterOperation` 按 tape 生效，且必须提供 `Backward`；`Forward` 对 JVP 是可选的。

## 限制

- 只有 float32/float64 可以携带梯度。Add/Mul 要求形状完全相同；Sum 将所有元素归约为标量。
- 尚不支持梯度广播、matmul、卷积、高阶导数或激活检查点。

## 参见

- [Autograd API](../../AUTOGRAD_API.md)
- [`nn` 包](nn.md) · [`tensor` 包](tensor.md)
