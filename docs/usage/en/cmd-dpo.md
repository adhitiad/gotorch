# `cmd/dpo` executable

> Status: `Implemented` · Path: `cmd/dpo/main.go` · Phase: P8

## Summary

A manual Direct Preference Optimization (DPO) example with a policy model and a reference model. The `chosen`/`rejected` pairs are deterministic fixtures; loss is computed with a fixed beta.

## Usage

```bash
go run ./cmd/dpo
```

The data shape used:

```go
type pair struct {
	chosen   []int64
	rejected []int64
}

samples := []pair{
	{[]int64{1, 2, 3}, []int64{4, 5}},
	{[]int64{6, 7}, []int64{8, 9}},
}
```

## Contracts

- The policy and reference models are built with the same architecture; the reference is not updated by the optimizer.
- For each pair, policy/reference logits are computed on `chosen` and `rejected`, followed by the DPO loss with `beta`.
- Gradients flow only to the policy; `optimizer.Step` uses the policy parameters.
- The final output shows the average loss per epoch and the `beta` value, deterministic for the same fixtures.

## Limitations

- This is a numerical demonstration with small tensors, not `training.DPOTrainer` and not a language model.
- There is no tokenizer, JSONL dataset, checkpoint, or real preference evaluation.
- The `training.DPOSample` contract is not used in this executable.

## See also

- [`training` package](training.md)
- [`data` package](data.md)
- [`cmd/sft` example](cmd-sft.md)
