# `cmd/dpo` 可执行文件

> 状态：`Implemented（已实现）` · 路径：`cmd/dpo/main.go` · 迭代：the training and inference runtime

## 概述

手工实现 Direct Preference Optimization（DPO）的示例，包含策略模型与参考模型。`chosen`/`rejected` 对是确定性 fixture；损失使用固定的 beta 计算。

## 用法

```bash
go run ./cmd/dpo
```
使用的数据结构如下：

```go
type pair struct {
	chosen []int64
	rejected []int64
}

samples := []pair{
	{[]int64{1, 2, 3}, []int64{4, 5}},
	{[]int64{6, 7}, []int64{8, 9}},
}
```

## 契约

- 策略模型和参考模型采用相同架构；优化器不会更新参考模型。
- 对每一对样本，计算策略/参考模型在 `chosen` 和 `rejected` 上的 logits，然后按 `beta` 计算 DPO 损失。
- 梯度只流向策略模型；`optimizer.Step` 使用策略模型的参数。
- 最终输出显示每个 epoch 的平均损失和 `beta` 值；对相同 fixture 结果是确定性的。

## 限制

- 这是使用小张量的数值演示，不是 `training.DPOTrainer`，也不是语言模型。
- 没有 tokenizer、JSONL 数据集、checkpoint 或真实偏好评估。
- 本可执行程序未使用 `training.DPOSample` 契约。

## 参见

- [`training` 包](training.md)
- [`data` 包](data.md)
- [`cmd/sft` 示例](cmd-sft.md)
