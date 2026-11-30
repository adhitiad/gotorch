# `optim` package

> Status: `Implemented` · Import: `github.com/adhitiad/gotorch/src/optim` · Phase: P5

## Summary

`optim` contains SGD (momentum, Nesterov, coupled weight decay), Adam/AdamW (decoupled decay), glob-based parameter selection, a learning-rate scheduler, and optimizer state serialization.

## Usage

```go
package main

import (
	"context"
	"fmt"

	"github.com/adhitiad/gotorch/src/autograd"
	"github.com/adhitiad/gotorch/src/nn"
	"github.com/adhitiad/gotorch/src/optim"
	"github.com/adhitiad/gotorch/src/tensor"
)

func main() {
	ctxBg := context.Background()
	tape := autograd.NewTape()
	defer tape.Close()
	ctx, err := nn.NewContext(tape)
	if err != nil {
		panic(err)
	}
	if err := nn.RegisterOperations(tape); err != nil {
		panic(err)
	}

	module, err := nn.NewModule("demo")
	if err != nil {
		panic(err)
	}
	defer module.Close()
	value, err := tensor.From([]float32{2}, 1)
	if err != nil {
		panic(err)
	}
	param, err := nn.NewParameter("w", value, true)
	if err != nil {
		panic(err)
	}
	defer param.Close()
	if err := module.RegisterParameter("w", param); err != nil {
		panic(err)
	}

	variable, err := ctx.Variable(param)
	if err != nil {
		panic(err)
	}
	loss, err := tape.Sum(variable)
	if err != nil {
		panic(err)
	}
	if err := tape.Backward(ctxBg, loss); err != nil {
		panic(err)
	}

	optimizer, err := optim.NewSGD(optim.SGDConfig{LearningRate: 0.01, Momentum: 0.9})
	if err != nil {
		panic(err)
	}
	defer optimizer.Close()

	params := optim.Parameters(module)
	if err := optimizer.Step(ctx, params); err != nil {
		panic(err)
	}
	state, err := optimizer.MarshalState(params)
	if err != nil {
		panic(err)
	}
	fmt.Println(optimizer.Name(), optimizer.LearningRate(), len(state))

	schedule, err := optim.CosineSchedule(0.01, 0.0001, 100)
	if err != nil {
		panic(err)
	}
	if err := schedule.Step(optimizer); err != nil {
		panic(err)
	}
	fmt.Println(schedule.LastLearningRate())
}
```

## Contracts

- `Param` pairs a `*nn.Parameter` with its full name; `SelectParameters(module, "fc.*", "...")` uses glob patterns.
- `Step(ctx, params)` reads gradients already committed in the context; gradients must match in shape and dtype.
- Optimizer state is versioned and ordered by name; `MarshalState`/`UnmarshalState` use the same parameter order.
- Schedulers change the learning rate after `Step`; `Reset()` returns to the initial position.

## Limitations

- There are no 8-bit optimizers in this package; they live in `quantization.Optim8State`.
- SGD weight decay is coupled L2; AdamW uses decoupled decay when `AdamW: true`.

## See also

- [`nn` package](nn.md) · [`training` package](training.md)
- [`quantization` package](quantization.md)
