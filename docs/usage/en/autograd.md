# `autograd` package

> Status: `Implemented` · Import: `github.com/adhitiad/gotorch/src/autograd` · Phase: P2

## Summary

`Tape` records an append-only reverse-mode graph. `Variable` is a handle to a value together with its `requiresGrad` state. Built-ins available: `Add`, `Mul`, `Sum` for float32/float64, plus JVP and a finite-difference checker.

## Usage

```go
package main

import (
	"context"
	"fmt"

	"github.com/adhitiad/gotorch/src/autograd"
	"github.com/adhitiad/gotorch/src/tensor"
)

func main() {
	input, err := tensor.From([]float64{1, 2, 3}, 3)
	if err != nil {
		panic(err)
	}
	defer input.Close()

	tape := autograd.NewTape()
	defer tape.Close()

	x, err := tape.NewVariable(input, true)
	if err != nil {
		panic(err)
	}
	squared, err := tape.Mul(x, x)
	if err != nil {
		panic(err)
	}
	shifted, err := tape.Add(squared, x)
	if err != nil {
		panic(err)
	}
	loss, err := tape.Sum(shifted)
	if err != nil {
		panic(err)
	}
	if err := tape.Backward(context.Background(), loss); err != nil {
		panic(err)
	}

	grad, err := x.Grad()
	if err != nil {
		panic(err)
	}
	defer grad.Close()
	values, err := tensor.Read[float64](grad)
	if err != nil {
		panic(err)
	}
	fmt.Println(values) // [3 5 7]
}
```

## Contracts

- `NewVariable` copies the input tensor; closing the original tensor does not damage values in the graph.
- `Value()` and `Grad()` return new tensor copies owned by the caller.
- `Backward(ctx, target)` seeds the target with ones; `BackwardWithGradient(ctx, target, seed)` uses an explicit seed whose shape must match exactly.
- Gradients accumulate across `Backward` calls. `ZeroGrad()` clears all gradients; `ZeroGrad(v...)` clears only the selected ones.
- Gradient commits are transactional: cancellation or a VJP error leaves existing gradients unchanged.
- One tape may run only one `Backward`/`JVP` at a time. Different tapes can run in parallel.
- `RegisterOperation` is per-tape and requires `Backward`; `Forward` is optional for JVP.

## Limitations

- Only float32/float64 can carry gradients. Add/Mul require identical shapes; Sum reduces all elements to a scalar.
- No gradient broadcasting, matmul, convolution, higher-order derivatives, or activation checkpointing yet.

## See also

- [Autograd API](../../AUTOGRAD_API.md)
- [`nn` package](nn.md) · [`tensor` package](tensor.md)
