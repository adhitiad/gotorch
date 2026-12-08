# `cmd/gguf` executable

> Status: `Implemented` · Path: `cmd/gguf/main.go`

## Summary

An offline CLI for the Go-native GGUF runtime (TASK_14): inspect and
validate GGUF files, load a GGUF model and report its descriptor,
generate text from a prompt, benchmark load + forward, print the
signed-off quantized compatibility manifest, and negotiate ONNX
operator capabilities against the default CPU registry. Everything runs
in pure GoTorch; no Python, CGo, or external ONNX runtime is involved.

## Usage

```bash
go run ./cmd/gguf help
go run ./cmd/gguf inspect --path=model.gguf
go run ./cmd/gguf validate --path=model.gguf
go run ./cmd/gguf load --path=model.gguf --dtype=F32
go run ./cmd/gguf generate --path=model.gguf --prompt="hello" --max-new=16
go run ./cmd/gguf benchmark --path=model.gguf --runs=5
go run ./cmd/gguf manifest
go run ./cmd/gguf capabilities --path=model.onnx
```

| Command | Required flags | Purpose |
| --- | --- | --- |
| `inspect` | `--path` | Print version, alignment, metadata, and tensor list |
| `validate` | `--path` | Parse the file and verify tensor readability |
| `load` | `--path`, optional `--dtype` (default `F32`) | Load the model and print its descriptor/manifest summary |
| `generate` | `--path`, `--prompt`, optional `--max-new` | Generate text; prefers the tokenizer bound from GGUF metadata, falling back to a tiny demo tokenizer |
| `benchmark` | `--path`, optional `--runs` (default 5) | Time load plus repeated forward on a fixed dummy input, with heap/payload metrics |
| `manifest` | optional `--platform` (`GOOS/GOARCH`) | Print the quantized compatibility manifest as JSON |
| `capabilities` | `--path` (ONNX file) | Negotiate ONNX operators against the default CPU registry (JSON) |

## Contracts

- Argument errors (missing flags, unknown command) exit with code `2`;
  parse/load/generate failures exit with code `1`; success exits `0`.
- `generate` caps total tokens at 128 or the model's maximum positions,
  whichever is smaller, so generation never exceeds the model context.
- `benchmark` uses the fixed dummy input `[0 1 2 3]`; its tokens/sec and
  heap figures are comparative, not quality claims.

## Limitations

- Only the GGUF architectures in the supported inference subset load;
  unsupported architectures or tensor types fail explicitly at load.
- `generate` without a GGUF-bound tokenizer uses a tiny demo BPE vocab
  (pad/bos/eos + `a`, `b`, `c`) so prompts are demonstrable; real text
  quality requires a model-bound tokenizer.
- `capabilities` reports the closed CPU operator registry subset; a
  missing recommended backend is reported on stderr, not hidden.

## See also

- [`inference` package](inference.md)
- [`interop` package](interop.md)
- [Developer tooling](../../README.md)
