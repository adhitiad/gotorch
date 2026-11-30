# `cmd/inference` executable

> Status: `Implemented` · Path: `cmd/inference/main.go` · Phase: P8

## Summary

A Go-only inference example with a small MLP: `Linear(4,8) -> ReLU -> Linear(8,1)`. The model is built with deterministic weights from seed `42`; there is no Python, CGo, or external weight file.

## Usage

```bash
go run ./cmd/inference
```

An excerpt of the code used to assemble the model:

```go
type mlp struct {
	*nn.ModuleBase
	fc1  *nn.Linear
	relu *nn.Activation
	fc2  *nn.Linear
}

func newMLP(rngSeed int64) (*mlp, error) {
	base, err := nn.NewModule("mlp")
	if err != nil {
		return nil, err
	}
	rng := nn.NewRNG(rngSeed)
	fc1, err := nn.NewLinear("fc1", nn.LinearConfig{In: 4, Out: 8, DType: dtype.Float32, Bias: true, RNG: rng})
	if err != nil {
		return nil, err
	}
	relu, err := nn.NewReLU("relu")
	if err != nil {
		return nil, err
	}
	fc2, err := nn.NewLinear("fc2", nn.LinearConfig{In: 8, Out: 1, DType: dtype.Float32, Bias: true, RNG: rng})
	if err != nil {
		return nil, err
	}
	if err := base.RegisterModule(fc1); err != nil {
		return nil, err
	}
	if err := base.RegisterModule(relu); err != nil {
		return nil, err
	}
	if err := base.RegisterModule(fc2); err != nil {
		return nil, err
	}
	return &mlp{ModuleBase: base, fc1: fc1, relu: relu, fc2: fc2}, nil
}
```

## Contracts

- Input is a `Float32` tensor shaped `[2, 4]` (two samples, four features).
- `nn.RegisterOperations(tape)` must be called before forward so layers can record differentiable operations.
- `tape.NewVariable(inputTensor, false)` marks the input as not requiring gradients.
- The printed output includes the output shape and prediction values; both are deterministic for the same seed.

## Limitations

- This example does not use `src/inference.Session`; it shows direct model wiring.
- There is no tokenizer, checkpoint loader, or concurrent serving.
- Weights are not saved to disk; every run reinitializes them from the seed.

## See also

- [`inference` package](inference.md)
- [`nn` package](nn.md)
- [`autograd` package](autograd.md)
