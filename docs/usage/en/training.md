# `training` package

> Status: `Implemented` · Import: `github.com/adhitiad/gotorch/src/training` · Phase: P8

## Summary

`training` provides train/evaluation loops, callbacks and metrics, gradient clipping, checkpoints and resume, plus trainer recipes for SFT, DPO, reward model, and PPO.

## Usage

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

## Contracts

- `TrainStepFunc` runs one batch (forward + backward) and returns the loss; the loop aggregates metrics and invokes callbacks.
- `Config.EpochTimeout` bounds one epoch; zero means no limit. Cancellation is returned as `ctx.Err()`.
- `GradientClipper.Clip(ctx, params)` returns the global norm and scale factor.
- Checkpoints and `SaveResumePoint` store the model, optimizer, scheduler, RNG, and progress atomically. `CleanPartialCheckpoint` removes partial files.
- `SFTTrainer`, `DPOTrainer`, `RewardTrainer`, and `PPOTrainer` use already-tokenized samples (`SFTSample`, `DPOSample`, etc.).

## Limitations

- PPO must not be advertised as supported before its stability tests pass; see the status notes in `docs/TASK.md`.
- The recipes in `cmd/sft`, `cmd/lora`, and `cmd/dpo` are small examples with deterministic fixtures, not full-scale production trainers.

## See also

- [`inference` package](inference.md) · [`generation` package](generation.md)
- [`data` package](data.md) · [`cmd/sft` example](cmd-sft.md)
