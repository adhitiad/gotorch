# `peft` package

> Status: `Implemented` · Import: `github.com/adhitiad/gotorch/src/peft` · Phase: P5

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
- `TrainableParameters` returns only parameters with `RequiresGrad() == true`.
- `WrapLinear` wraps `peft.Projector`; the base remains usable after the adapter is removed/merged.
- `Merge()` and `Unmerge()` are transactional: base weights are unchanged if the operation fails.
- `MarshalState`/`LoadState` store adapter parameters, not base weights.

## Limitations

- IA3, prompt tuning, and prefix tuning are prototypes with their own contract limits; they are not yet equivalent to LoRA in production testing.
- LoRA is not automatically integrated with a UI/CLI; see `cmd/lora` for a usage example.

## See also

- [ADR P5 Context and PEFT](../../adr/0004-p5-context-and-peft-boundaries.md)
- [`nn` package](nn.md) · [`cmd/lora`](../../../cmd/lora/main.go)
