# `training` パッケージ

> ステータス: `Implemented（実装済み）` · インポート: `github.com/adhitiad/gotorch/src/training`

## 概要

`training` は学習・評価ループ、コールバックと指標、勾配クリッピング、チェックポイントと再開、SFT、DPO、報酬モデル、PPO のレシピトレーナーを提供します。

## 使い方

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

## 契約

- `TrainStepFunc` は 1 つのバッチ（forward + backward）を実行して損失を返します。ループは指標の集約とコールバックの呼び出しを担当します。
- Trainer lifecycle: `State()`, `Progress()`, `Reset()`, and `Close()` on `Trainer`/`TrainLoop`/`EvalLoop`/`OptimizerTrainer`; states `initialized`/`training`/`evaluating`/`checkpointing`/`completed`/`cancelled`/`failed`/`closed`. Re-running after a terminal state restarts from epoch 1 with reset progress; closed trainers reject runs with `errs.ErrInvalidState`.
- `Config.EpochTimeout` は 1 エポックを制限します。0 は無制限を意味します。キャンセルは `ctx.Err` として返されます。
- `GradientClipper.Clip(ctx, params)` はグローバルノルムとスケール係数を返します。
- `LossScaler` provides dynamic loss scaling with skip-step semantics (`WithLossScaler` on `OptimizerTrainer`; DDP wires `LossScale` config likewise). Gradient accumulation is exact-mean (`WithGradientAccumulationSteps`); SFT weighting is per-token.
- Recipes: `RecipeConfig` binds optimizer/scheduler/clipping/accumulation/evaluation/early-stopping settings; `MLPRegressor` and `TransformerRecipe` are deterministic end-to-end recipes with full-state checkpoint/restore (see `go run ./cmd/examples mlp` and `go run ./cmd/examples transformer`).
- Loaded-model SFT: `LoadedModelRecipe` は組み立て済みの float32 `transformer.DecoderOnlyModel`（例: TASK_32 ローダー製）とその tokenizer を、バージョン付きチャットテンプレートの collate によるラベル付きバッチに結び付けます。モデル/tokenizer は呼び出し側の所有のままで、packed な forward-only ヘッド/埋め込みは拒否され、`Checkpoint`/`Restore` はモデル/オプティマイザ/スケジューラ/サンプラー/RNG 状態に加えてソース/tokenizer/テンプレート識別情報を保存します（[`cmd/sft`](cmd-sft.md) と TASK_34 認定記録を参照）。`SFTTrainer.TrainBatches` は `SFTBatch` 値（平坦な input ID、位置合わせされた `-100` ラベル、1/0 attention mask）を使用します。
- DPO/reward/PPO trainers are gated capabilities with declared limitations (DPO uses mean per-token log-probs; PPO is single-pass on-policy with a trained value head and adaptive KL; reward training is Bradley–Terry with held-out evaluation). All three expose `Metrics()`; see the limitations section.
- Checkpoints (format v3, SHA-256 integrity-checked; v1/v2 still readable) and `SaveResumePoint` store the model, optimizer, scheduler state, sampler state, RNG, and progress atomically. `RestoreAll` restores all components with rollback on failure. `CleanPartialCheckpoint` removes partial files.
- `SFTTrainer`、`DPOTrainer`、`RewardTrainer`、`PPOTrainer` はトークナイズ済みのサンプル（`SFTSample`、`DPOSample` など）を使用します。

## 制限

- DPO/PPO/報酬トレーナーは限定された単一プロセス機能です。DPO は古典的な合計ではなくトークン平均の log-probability を使用し、PPO は複数エポックでの ratio 再利用を行わない単回 on-policy です。環境ロールアウトと報酬スコアリングは呼び出し側が `PPOSample` を通じて提供します。
- `cmd/lora`、`cmd/dpo` のレシピは決定的なフィクスチャを使った小さな例であり、本番規模のトレーナーではありません。`cmd/sft` は呼び出し側が用意するチェックポイント、tokenizer、データセットファイルで本番トレーナー経路を駆動する CLI です。
- Throughput is host-specific: run `go test -run '^$' -bench . -benchmem ./src/training` on the target host before capacity decisions (the distributed side documents its measured overhead in `DISTRIBUTED.md`).

## 関連項目

- [`inference` パッケージ](inference.md) · [`generation` パッケージ](generation.md)
- [`data` パッケージ](data.md) · [`cmd/sft` の例](cmd-sft.md)
