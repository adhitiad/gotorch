# Progressive tutorials

## Scope

`cmd/examples` contains runnable tutorials for inference, training, interop, and local runtime workflows. Each tutorial uses shipped APIs and avoids Python, CUDA, CGo, and external model downloads.

## Available tutorials

```bash
go run ./cmd/examples help
go run ./cmd/examples inference
go run ./cmd/examples training
go run ./cmd/examples mlp
go run ./cmd/examples transformer
go run ./cmd/examples distributed
go run ./cmd/examples compiled
go run ./cmd/examples interop
go run ./cmd/examples arch
go run ./cmd/examples bundle
go run ./cmd/examples backend
```

`bundle` is a supported-subset end-to-end workflow for a synthetic decoder-only bundle: verify bundle -> load bundle -> generate/infer -> export new bundle -> serve locally (httptest). Fine-tune is explicitly skipped in this workflow because an end-to-end fine-tune+reload path for the same bundle runtime subset is not claimed as supported.

## Limits

These tutorials demonstrate API composition and local correctness. They are not performance baselines and do not claim every architecture, tokenizer, dtype, operator, or model bundle is supported.

## Verification

```bash
go test ./cmd/examples -count=1
go run ./cmd/examples bundle
```