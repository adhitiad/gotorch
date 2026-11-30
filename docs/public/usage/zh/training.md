# `training` 包

> 状态：`Implemented（已实现）` · 导入路径：`github.com/adhitiad/gotorch/src/training` · 迭代：the training and inference runtime

## 概述

`training` 提供训练/评估循环、回调与指标、梯度裁剪、checkpoint 与恢复，以及 SFT、DPO、reward model 和 PPO 的 recipe trainer。

## 用法

```go
package main

import (
	"context"
	"fmt"

	"github.com/adhitiad/gotorch/src/nn"
	"github.com/adhitiad/gotorch/src/training"
)

func main {
	ctx := context.Background
	config, err := training.NewConfig(2, 0.01)
	if err != nil {
 panic(err)
	}
	metrics := training.NewMetricSet(training.NewLossMetric)

	step := func(ctx context.Context, epoch int, batchIndex int64) (float64, error) {
 return 1.0/float64(batchIndex+1) - float64(epoch)*0.01, nil
	}
	loop, err := training.NewTrainLoop(config.Epochs, 4, step, metrics, nil)
	if err != nil {
 panic(err)
	}
	result, err := loop.Run(ctx)
	if err != nil {
 panic(err)
	}
	fmt.Println(result.EpochsCompleted, result.FinalLoss, metrics.Values)

	state := nn.NewStateDict
	defer state.Close
	checkpoint := training.NewCheckpoint(1, 10, 0.01, 42, state)
	if err := checkpoint.Validate; err != nil {
 panic(err)
	}
	data, err := checkpoint.MarshalBinary
	if err != nil {
 panic(err)
	}
	fmt.Println("checkpoint bytes:", len(data))
}
```

## 契约

- `TrainStepFunc` 执行一个 batch（forward + backward）并返回损失；循环负责聚合指标并调用回调。
- `Config.EpochTimeout` 限制单个 epoch；零表示无限制。取消会作为 `ctx.Err` 返回。
- `GradientClipper.Clip(ctx, params)` 返回全局范数和缩放因子。
- checkpoint 与 `SaveResumePoint` 以原子方式保存模型、optimizer、scheduler、RNG 和进度。`CleanPartialCheckpoint` 清理不完整的文件。
- `SFTTrainer`、`DPOTrainer`、`RewardTrainer` 和 `PPOTrainer` 使用已经分词的样本（`SFTSample`、`DPOSample` 等）。

## 限制

- 在稳定性测试通过之前，不得宣称支持 PPO；参见 `the project checklist` 中的状态说明。
- `cmd/sft`、`cmd/lora` 和 `cmd/dpo` 中的 recipe 是使用确定性 fixture 的小示例，不是完整生产级 trainer。

## 参见

- [`inference` 包](inference.md) · [`generation` 包](generation.md)
- [`data` 包](data.md) · [`cmd/sft` 示例](cmd-sft.md)
