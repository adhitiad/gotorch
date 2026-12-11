# `cmd/lora` 可执行文件

> 状态：`Implemented（已实现）` · 路径：`cmd/lora/main.go` · 迭代：the training and inference runtime

## 概述

演示冻结基础权重并在线性层上训练 LoRA adapter 的示例。会显示可训练参数数量、损失以及应用 adapter 后的 forward 结果。

## 用法

```bash
go run ./cmd/lora
```
核心代码片段：

```go
if err := peft.Freeze(base); err != nil {
	return err
}
adapter, err := peft.NewAdapter("adapter")
if err != nil {
	return err
}
lora, err := adapter.WrapLinear("lora_fc", base, peft.LoRAConfig{
	Rank: 1, Alpha: 2.0, DType: dtype.Float32, RNG: rand.New(rand.NewSource(7)),
})
if err != nil {
	return err
}
trainable, err := peft.TrainableParameters(adapter)
if err != nil {
	return err
}
fmt.Println("trainable:", len(trainable), "merged:", lora.IsMerged())
```

## 契约

- `peft.Freeze` 将基础参数的 `RequiresGrad` 设为 false。
- `TrainableParameters` 只统计仍需梯度的参数，即 adapter 参数。
- `adapter.WrapLinear` 用 `LoRALinear` 替换基础层的调用。
- `Merge`/`Unmerge` 可用，但本示例未调用；可通过 `IsMerged` 检查权重是否已合并。

## 限制

- 示例不将 adapter 状态保存到磁盘，也不使用 `training.SFTTrainer`；模型级 LoRA 训练和独立 adapter 文件是库 API（`training.NewLoadedModelRecipeWithAdapter`、`peft.SaveAdapterFile`），不是本可执行程序的标志。
- 本可执行程序未集成 QLoRA；参见 `src/quantization.QLoRALayer`。
- 损失和输出依赖固定种子，而非真实数据。

## 参见

- [`peft` 包](peft.md)
- [`quantization` 包](quantization.md)
- [`cmd/sft` 示例](cmd-sft.md)
