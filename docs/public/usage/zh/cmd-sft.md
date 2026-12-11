# `cmd/sft` 可执行文件

> 状态：`Implemented（已实现）` · 路径：`cmd/sft/main.go` · 迭代：the training and inference runtime

## 概述

手工实现监督微调（SFT）的示例，使用小模型、MSE 损失和 SGD。数据集是代码内的确定性 fixture；不读取任何文件或网络。

## 用法

```bash
go run ./cmd/sft
```
示例演示的主流程如下：

```go
tape := autograd.NewTape()
defer tape.Close()

ctx, err := nn.NewContext(tape)
if err != nil {
	return err
}
if err := nn.RegisterOperations(tape); err != nil {
	return err
}

optimizer, err := optim.NewSGD(optim.SGDConfig{LearningRate: 0.01})
if err != nil {
	return err
}
defer optimizer.Close()
```

## 契约

- 每个样本 forward 时输入设置 `requiresGrad = true`，然后用 `nn.NewMSELoss` 计算损失。
- `tape.Backward` 之后调用 `optimizer.Step(ctx, optim.Parameters(model))`。
- 每步之间调用 `tape.ZeroGrad`，避免梯度跨 batch 累加。
- 每个 epoch 结束时 `fmt.Printf` 打印 `avg_loss`；相同 fixture 的输出是确定性的。

## 限制

- 这不是 `training.SFTTrainer`；示例手写循环以展示 autograd 契约。
- 没有 checkpoint、early stopping、梯度裁剪或混合精度。
- 数据集是合成数据，不代表 the data engine 的指令格式。

## 参见

- [`training` 包](training.md)
- [`optim` 包](optim.md)
- [`cmd/dpo` 示例](cmd-dpo.md)
