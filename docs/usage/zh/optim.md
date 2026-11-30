# `optim` 包

> 状态：`Implemented（已实现）` · 导入路径：`github.com/adhitiad/gotorch/src/optim` · 阶段：P5

## 概述

`optim` 包含 SGD（momentum、Nesterov、coupled weight decay）、Adam/AdamW（解耦 decay）、基于 glob 的参数选择、learning-rate scheduler 以及 optimizer state 序列化。

## 用法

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

## 契约

- `Param` 将 `*nn.Parameter` 与其完整名称配对；`SelectParameters(module, "fc.*", "...")` 使用 glob 模式。
- `Step(ctx, params)` 读取 context 中已提交的梯度；梯度的形状和 dtype 必须匹配。
- optimizer state 带版本且按名称排序；`MarshalState`/`UnmarshalState` 使用相同的参数顺序。
- scheduler 在 `Step` 之后修改学习率；`Reset()` 恢复到初始位置。

## 限制

- 本包没有 8-bit optimizer；实现位于 `quantization.Optim8State`。
- SGD 的 weight decay 是 coupled L2；当 `AdamW: true` 时 AdamW 使用解耦 decay。

## 参见

- [`nn` 包](nn.md) · [`training` 包](training.md)
- [`quantization` 包](quantization.md)
