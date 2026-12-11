# `peft` package

> Status: `Implemented` · Import: `github.com/adhitiad/gotorch/src/peft`

## Summary

`peft` provides name-based freeze/unfreeze, enumeration of trainable parameters, LoRA with transactional merge/unmerge, adapter state, and prototypes of IA3, prompt tuning, and prefix tuning.

## Usage

```go
package main

import (
	"fmt"
	"math/rand"

	"github.com/adhitiad/gotorch/src/dtype"
	"github.com/adhitiad/gotorch/src/nn"
	"github.com/adhitiad/gotorch/src/peft"
)

func main() {
	base, err := nn.NewLinear("base", nn.LinearConfig{
 In: 4, Out: 2, DType: dtype.Float32, Bias: true, RNG: nn.NewRNG(42),
	})
	if err != nil {
 panic(err)
	}
	defer base.Close()

	if err := peft.Freeze(base); err != nil {
 panic(err)
	}

	adapter, err := peft.NewAdapter("adapter")
	if err != nil {
 panic(err)
	}
	lora, err := adapter.WrapLinear("lora_fc", base, peft.LoRAConfig{
 Rank: 1, Alpha: 2.0, DType: dtype.Float32, RNG: rand.New(rand.NewSource(7)),
	})
	if err != nil {
 panic(err)
	}

	trainable, err := peft.TrainableParameters(adapter)
	if err != nil {
 panic(err)
	}
	fmt.Println("trainable:", len(trainable), "merged:", lora.IsMerged())

	state, err := adapter.MarshalState()
	if err != nil {
 panic(err)
	}
	fmt.Println("state bytes:", len(state))
}
```

## Contracts

- `Freeze`/`Unfreeze` accept an optional name pattern; without a pattern they apply to the whole module.
- `TrainableParameters` returns only parameters with `RequiresGrad == true`.
- `WrapLinear` wraps `peft.Projector`; the base remains usable after the adapter is merged.
- `Merge` and `Unmerge` are transactional: base weights are unchanged if the operation fails.
- `MarshalState`/`LoadState` store adapter parameters, not base weights.
- `SetEnabled(false)` on a wrapper or the whole `Adapter` makes forward return exactly the base output; enabled state is independent of merged state. There is no adapter dropout (forward does not branch on train/eval mode).
- `InjectLoRAIntoDecoderOnly` wraps selected decoder projectors atomically (default query+value), records each wrapper's logical target, rank, and alpha, and rejects adapter/base dtype mismatches before any swap. `RemoveLoRAFromDecoderOnly` restores the original linear layers transactionally; removal is terminal for that adapter instance.
- `SaveAdapterFile`/`LoadAdapterFile` persist an adapter independently of the base checkpoint (versioned manifest with base model ID/revision, architecture, targets, digests) and reject incompatible revisions or configurations before mutating the live model.
- Model-backed LoRA training uses `training.NewLoadedModelRecipeWithAdapter` with the existing `SFTTrainer` (adapter parameters bind through `WithExtraTrainableParameters`); training checkpoints are format v4 and carry the adapter state. See the PEFT contracts in [Neural Networks](../../api/NEURAL_NETWORKS.md).

## Limitations

- IA3, prompt tuning, and prefix tuning are prototypes with their own contract limits; they are not yet equivalent to LoRA in production testing.
- `cmd/lora` remains a minimal single-Linear example; the qualified model-backed path is the recipe API above, scoped to query+value attention on the TASK_32 llama-family float32 eager route. QLoRA training is not integrated here; see `src/quantization.QLoRALayer` for the quantized composition.

## See also

- [Context and PEFT decision](../../adr/0004-context-and-peft-boundaries.md)
- [`nn` package](nn.md) · [`cmd/lora`](../../../../cmd/lora/main.go)
