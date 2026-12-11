# `cmd/lora` executable

> Status: `Implemented` · Path: `cmd/lora/main.go`

## Summary

An example of freezing base weights and training a LoRA adapter on a linear layer. It shows the number of trainable parameters, loss, and the forward result after the adapter is applied.

## Usage

```bash
go run ./cmd/lora
```
Core code excerpt:

```go
if err := peft.Freeze(base); err != nil {
	return err
}
adapter, err := peft.NewAdapter("adapter")
if err != nil {
	return err
}
lora, err := adapter.WrapLinear("lora_fc", base, peft.LoRAConfig{
	Rank: 1, Alpha: 2.0, DType: dtype.Float32, RNG: rand.New(rand.NewSource(7)),
})
if err != nil {
	return err
}
trainable, err := peft.TrainableParameters(adapter)
if err != nil {
	return err
}
fmt.Println("trainable:", len(trainable), "merged:", lora.IsMerged())
```

## Contracts

- `peft.Freeze` sets `RequiresGrad` on base parameters to false.
- `TrainableParameters` counts only parameters that still require gradients, namely the adapter.
- `adapter.WrapLinear` replaces the base layer call with `LoRALinear`.
- `Merge`/`Unmerge` are available but not called in this example; weight mixing can be checked with `IsMerged`.

## Limitations

- The example does not save adapter state to disk and does not use `training.SFTTrainer`; model-backed LoRA training and standalone adapter files are library APIs (`training.NewLoadedModelRecipeWithAdapter`, `peft.SaveAdapterFile`), not flags on this executable.
- There is no QLoRA integration in this executable; see `src/quantization.QLoRALayer`.
- Loss and output depend on fixed seeds, not real data.

## See also

- [`peft` package](peft.md)
- [`quantization` package](quantization.md)
- [`cmd/sft` example](cmd-sft.md)
