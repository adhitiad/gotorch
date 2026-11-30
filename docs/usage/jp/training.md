# `training` パッケージ

> ステータス: `Implemented（実装済み）` · インポート: `github.com/adhitiad/gotorch/src/training` · フェーズ: P8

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
	fmt.Println(result.EpochsCompleted, result.FinalLoss, metrics.Values())

	state := nn.NewStateDict()
	defer state.Close()
	checkpoint := training.NewCheckpoint(1, 10, 0.01, 42, state)
	if err := checkpoint.Validate(); err != nil {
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
- `Config.EpochTimeout` は 1 エポックを制限します。0 は無制限を意味します。キャンセルは `ctx.Err()` として返されます。
- `GradientClipper.Clip(ctx, params)` はグローバルノルムとスケール係数を返します。
- チェックポイントと `SaveResumePoint` はモデル、オプティマイザ、スケジューラ、RNG、進捗を原子的に保存します。`CleanPartialCheckpoint` は不完全なファイルを削除します。
- `SFTTrainer`、`DPOTrainer`、`RewardTrainer`、`PPOTrainer` はトークナイズ済みのサンプル（`SFTSample`、`DPOSample` など）を使用します。

## 制限

- 安定性テストに合格するまで、PPO をサポート済みと宣伝してはなりません。`docs/TASK.md` のステータス注記を参照してください。
- `cmd/sft`、`cmd/lora`、`cmd/dpo` のレシピは決定的なフィクスチャを使った小さな例であり、本番規模のトレーナーではありません。

## 関連項目

- [`inference` パッケージ](inference.md) · [`generation` パッケージ](generation.md)
- [`data` パッケージ](data.md) · [`cmd/sft` の例](cmd-sft.md)
