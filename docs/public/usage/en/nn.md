# `nn` package

> Status: `Implemented` · Import: `github.com/adhitiad/gotorch/src/nn`

## Summary

`nn` contains modules, parameters, buffers, state dictionaries, layers (Linear, activations, norm, dropout, Conv2D/Pool2D), differentiable operations (embedding, RoPE, attention), and losses (MSE, cross-entropy).

## Usage

```go
package main

import (
	"fmt"

	"github.com/adhitiad/gotorch/src/autograd"
	"github.com/adhitiad/gotorch/src/dtype"
	"github.com/adhitiad/gotorch/src/nn"
	"github.com/adhitiad/gotorch/src/tensor"
)

func main() {
	tape := autograd.NewTape()
	defer tape.Close()

	ctx, err := nn.NewContext(tape)
	if err != nil {
 panic(err)
	}
	if err := nn.RegisterOperations(tape); err != nil {
 panic(err)
	}

	fc, err := nn.NewLinear("fc", nn.LinearConfig{
 In: 2, Out: 1, DType: dtype.Float32, Bias: true, RNG: nn.NewRNG(7),
	})
	if err != nil {
 panic(err)
	}
	defer fc.Close()

	inputTensor, err := tensor.From([]float32{0.5, -0.5}, 1, 2)
	if err != nil {
 panic(err)
	}
	input, err := tape.NewVariable(inputTensor, false)
	if err != nil {
 panic(err)
	}

	output, err := fc.Forward(ctx, input)
	if err != nil {
 panic(err)
	}
	outTensor, err := output.Value()
	if err != nil {
 panic(err)
	}
	defer outTensor.Close()
	values, err := tensor.Read[float32](outTensor)
	if err != nil {
 panic(err)
	}
	fmt.Println(values)
}
```

## Contracts

- `ModuleBase` forms a module tree; `Parameters` and `Buffers` return sorted fully qualified names.
- `Context` binds one tape to one leaf Variable per parameter. One context is used for one forward/backward cycle.
- `Parameter` and `Buffer` store tensors owned by the module; `Snapshot` returns a copy, `Update` replaces values transactionally.
- `Train(bool)` propagates to all children; dropout is active during training and disabled during eval.
- `StateDictOf` takes a copy of parameters and persistent buffers; `LoadStateDict` restores them with name/shape validation.
- Initialization is deterministic when a `*rand.Rand` is injected through the config.

- `PackedLinear` runs a packed GGML weight matrix without materializing float weights (inference-only; no gradients flow through packed weights).

## Limitations

- Conv2D/Pool2D support only NCHW layout. Attention uses additive masks and a stabilized softmax.
- There is no automatic mixed precision in this package; see `training.PrecisionPolicy` and `quantization`.

## See also

- [Neural networks](../../api/NEURAL_NETWORKS.md)
- [`optim` package](optim.md) · [`transformer` package](transformer.md) · [`peft` package](peft.md)
