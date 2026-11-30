# `cmd/sft` executable

> Status: `Implemented` · Path: `cmd/sft/main.go` · Phase: P8

## Summary

A manual supervised fine-tuning (SFT) example with a small model, MSE loss, and SGD. The dataset is a deterministic fixture in the code; no files or network resources are read.

## Usage

```bash
go run ./cmd/sft
```

The main flow illustrated:

```go
tape := autograd.NewTape()
defer tape.Close()

ctx, err := nn.NewContext(tape)
if err != nil {
	return err
}
if err := nn.RegisterOperations(tape); err != nil {
	return err
}

optimizer, err := optim.NewSGD(optim.SGDConfig{LearningRate: 0.01})
if err != nil {
	return err
}
defer optimizer.Close()
```

## Contracts

- Each sample performs forward with `requiresGrad = true` on the input, then loss is computed with `nn.NewMSELoss`.
- `tape.Backward` is followed by `optimizer.Step(ctx, optim.Parameters(model))`.
- `tape.ZeroGrad()` is called between steps so gradients do not accumulate across batches.
- `fmt.Printf` at the end of each epoch shows `avg_loss`; output is deterministic for the same fixture.

## Limitations

- This is not `training.SFTTrainer`; the example writes a manual loop to demonstrate the autograd contracts.
- There is no checkpointing, early stopping, gradient clipping, or mixed precision.
- The dataset is synthetic and does not represent the P6 instruction format.

## See also

- [`training` package](training.md)
- [`optim` package](optim.md)
- [`cmd/dpo` example](cmd-dpo.md)
