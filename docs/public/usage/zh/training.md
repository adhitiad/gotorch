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

func main() {
	ctx := context.Background()
	config, err := training.NewConfig(2, 0.01)
	if err != nil {
 panic(err)
	}
	metrics := training.NewMetricSet(training.NewLossMetric())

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

	state := nn.NewStateDict()
	defer state.Close()
	checkpoint := training.NewCheckpoint(1, 10, 0.01, 42, state)
	if err := checkpoint.Validate; err != nil {
 panic(err)
	}
	data, err := checkpoint.MarshalBinary()
	if err != nil {
 panic(err)
	}
	fmt.Println("checkpoint bytes:", len(data))
}
```

## 契约

- `TrainStepFunc` 执行一个 batch（forward + backward）并返回损失；循环负责聚合指标并调用回调。
- Trainer lifecycle: `State()`, `Progress()`, `Reset()`, and `Close()` on `Trainer`/`TrainLoop`/`EvalLoop`/`OptimizerTrainer`; states `initialized`/`training`/`evaluating`/`checkpointing`/`completed`/`cancelled`/`failed`/`closed`. Re-running after a terminal state restarts from epoch 1 with reset progress; closed trainers reject runs with `errs.ErrInvalidState`.
- `Config.EpochTimeout` 限制单个 epoch；零表示无限制。取消会作为 `ctx.Err` 返回。
- `GradientClipper.Clip(ctx, params)` 返回全局范数和缩放因子。
- `LossScaler` provides dynamic loss scaling with skip-step semantics (`WithLossScaler` on `OptimizerTrainer`; DDP wires `LossScale` config likewise). Gradient accumulation is exact-mean (`WithGradientAccumulationSteps`); SFT weighting is per-token.
- Recipes: `RecipeConfig` binds optimizer/scheduler/clipping/accumulation/evaluation/early-stopping settings; `MLPRegressor` and `TransformerRecipe` are deterministic end-to-end recipes with full-state checkpoint/restore (see `go run ./cmd/examples mlp` and `go run ./cmd/examples transformer`).
- 加载模型 SFT：`LoadedModelRecipe` 将已组装的 float32 `transformer.DecoderOnlyModel`（例如来自 TASK_32 加载器）及其 tokenizer 绑定到版本化聊天模板 collate 产生的带标签批次；模型/tokenizer 仍归调用方所有，packed 的仅前向 head/embedding 会被拒绝，`Checkpoint`/`Restore` 在模型/优化器/调度器/采样器/RNG 状态之外还保存源/tokenizer/模板身份（见 [`cmd/sft`](cmd-sft.md) 与 TASK_34 资格记录）。`SFTTrainer.TrainBatches` 使用 `SFTBatch` 值（扁平 input ID、与位置对齐的 `-100` 标签、1/0 attention mask）。
- DPO/reward/PPO trainers are gated capabilities with declared limitations (DPO uses mean per-token log-probs; PPO is single-pass on-policy with a trained value head and adaptive KL; reward training is Bradley–Terry with held-out evaluation). All three expose `Metrics()`; see the limitations section.
- Checkpoints (format v3, SHA-256 integrity-checked; v1/v2 still readable) and `SaveResumePoint` store the model, optimizer, scheduler state, sampler state, RNG, and progress atomically. `RestoreAll` restores all components with rollback on failure. `CleanPartialCheckpoint` 清理不完整的文件。
- `SFTTrainer`、`DPOTrainer`、`RewardTrainer` 和 `PPOTrainer` 使用已经分词的样本（`SFTSample`、`DPOSample` 等）。

## 限制

- DPO/PPO/奖励训练器是受限的单进程能力：DPO 使用逐 token 平均 log-probability（而非经典求和）；PPO 是单轮 on-policy，不进行多 epoch ratio 复用。环境 rollout 和奖励评分由调用方通过 `PPOSample` 提供。
- `cmd/lora` 和 `cmd/dpo` 中的 recipe 是使用确定性 fixture 的小示例，不是完整生产级 trainer。`cmd/sft` 是由调用方提供的检查点、tokenizer 与数据集文件驱动的生产训练路径的 CLI。
- Throughput is host-specific: run `go test -run '^$' -bench . -benchmem ./src/training` on the target host before capacity decisions (the distributed side documents its measured overhead in `DISTRIBUTED.md`).

## 参见

- [`inference` 包](inference.md) · [`generation` 包](generation.md)
- [`data` 包](data.md) · [`cmd/sft` 示例](cmd-sft.md)
