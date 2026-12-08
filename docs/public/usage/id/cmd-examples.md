# cmd-examples guide

> Status: `Implemented` · Executable: `cmd/examples/main.go` · Language: Bahasa Indonesia

## Summary

Runnable inference, training and distributed tutorials using shipped APIs.

## Usage

```bash
go run ./cmd/examples
go run ./cmd/examples --list
go run ./cmd/examples workflow
go run ./cmd/examples rag
```

## Contract

Tutorials use deterministic synthetic data and bounded local execution. They are not performance baselines.

## Verification

```bash
go test ./cmd/examples -count=1
```

## See also

- `training`, `inference`, `distributed`, `workflow` (tool workflow with streamed events), `rag` (document-grounded RAG)
- [Public documentation index](../../README.md)
