# `training` package

> Status: `Implemented` · Import: `github.com/adhitiad/gotorch/src/training`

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

## Contracts

- `TrainStepFunc` runs one batch (forward + backward) and returns the loss; the loop aggregates metrics and invokes callbacks.
- Trainer lifecycle: `State()`, `Progress()`, `Reset()`, and `Close()` on `Trainer`/`TrainLoop`/`EvalLoop`/`OptimizerTrainer`; states `initialized`/`training`/`evaluating`/`checkpointing`/`completed`/`cancelled`/`failed`/`closed`. Re-running after a terminal state restarts from epoch 1 with reset progress; closed trainers reject runs with `errs.ErrInvalidState`.
- `Config.EpochTimeout` bounds one epoch; zero means no limit. Cancellation is returned as `ctx.Err`.
- `GradientClipper.Clip(ctx, params)` returns the global norm and scale factor; it also supports per-element value clipping and rejects non-finite gradients with `errs.ErrNonFiniteGradient` before modifying anything.
- `LossScaler` provides dynamic loss scaling with skip-step semantics (`WithLossScaler` on `OptimizerTrainer`; DDP wires `LossScale` config likewise). Gradient accumulation is exact-mean (`WithGradientAccumulationSteps`); SFT weighting is per-token.
- Recipes: `RecipeConfig` binds optimizer/scheduler/clipping/accumulation/evaluation/early-stopping settings; `MLPRegressor` and `TransformerRecipe` are deterministic end-to-end recipes with full-state checkpoint/restore (see `go run ./cmd/examples mlp` and `go run ./cmd/examples transformer`).
- Loaded-model SFT: `LoadedModelRecipe` binds an already-assembled float32 `transformer.DecoderOnlyModel` (for example from the TASK_32 loader) plus its tokenizer to labeled batches from a versioned chat-template collate; the model/tokenizer stay caller-owned, packed forward-only heads/embeddings are rejected, and `Checkpoint`/`Restore` persist source/tokenizer/template identity next to model/optimizer/scheduler/sampler/RNG state (see [`cmd/sft`](cmd-sft.md) and the TASK_34 qualification record). `SFTTrainer.TrainBatches` consumes `SFTBatch` values (flat input IDs, position-aligned `-100` labels, 1/0 attention mask).
- DPO/reward/PPO trainers are gated capabilities with declared limitations (DPO uses mean per-token log-probs; PPO is single-pass on-policy with a trained value head and adaptive KL; reward training is Bradley–Terry with held-out evaluation). All three expose `Metrics()`; see the limitations section.
- Checkpoints (format v3, SHA-256 integrity-checked; v1/v2 still readable) and `SaveResumePoint` store the model, optimizer, scheduler state, sampler state, RNG, and progress atomically. `RestoreAll` restores all components with rollback on failure. `CleanPartialCheckpoint` removes partial files.
- `SFTTrainer`, `DPOTrainer`, `RewardTrainer`, and `PPOTrainer` use already-tokenized samples (`SFTSample`, `DPOSample`, etc.).

## Limitations

- DPO/PPO/reward trainers are gated, single-process capabilities: DPO uses mean per-token log-probs (not the classic summed log-probs); PPO is single-pass on-policy with no multi-epoch ratio reuse. Environment rollout and reward scoring are caller responsibilities supplied through `PPOSample`.
- The recipes in `cmd/lora` and `cmd/dpo` are small examples with deterministic fixtures, not full-scale production trainers. `cmd/sft` is a CLI over the production trainer path driven by caller-supplied checkpoint, tokenizer, and dataset files.
- Throughput is host-specific: run `go test -run '^$' -bench . -benchmem ./src/training` on the target host before capacity decisions (the distributed side documents its measured overhead in `DISTRIBUTED.md`).

## See also

- [`inference` package](inference.md) · [`generation` package](generation.md)
- [`data` package](data.md) · [`cmd/sft` example](cmd-sft.md)
