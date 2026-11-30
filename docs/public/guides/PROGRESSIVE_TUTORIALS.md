# Progressive tutorials

## Scope

`cmd/examples` contains runnable tutorials for inference, training and distributed execution. Each tutorial uses only shipped APIs and avoids Python, CUDA, CGo and external model downloads.

## Available tutorials

```bash
go run ./cmd/examples
go run ./cmd/examples --list
```
The tutorial runner prints one tutorial at a time and supports a bounded selection flag. Training uses deterministic synthetic data. Distributed examples use Go processes and the in-memory transport; no network service is required.

## Limits

These tutorials demonstrate API composition and local correctness. They are not performance baselines and do not claim every architecture, tokenizer, dtype or operator is supported.

## Verification

```bash
go test ./cmd/examples -count=1
go run ./cmd/examples
```