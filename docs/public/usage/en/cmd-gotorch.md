# `cmd/gotorch` executable

> Status: `Implemented` · Path: `cmd/gotorch/main.go`

## Summary

A CLI for GoTorch data utilities and runtime inspection. Commands: `version`, `help`, `tokenize`, `env`, `model`, `validate`, `dispatch`, `registry`, `profile`.

## Usage

```bash
go run ./cmd/gotorch version
go run ./cmd/gotorch tokenize --tokenizer=byte --text="halo dunia"
go run ./cmd/gotorch tokenize --tokenizer=bpe --text="hello world" --vocab=200
go run ./cmd/gotorch tokenize --tokenizer=wordpiece --text="hello world" --vocab=200
go run ./cmd/gotorch tokenize --tokenizer=unigram --text="hello world" --vocab=200
go run ./cmd/gotorch env
go run ./cmd/gotorch dispatch --op=add --dtype=float32 --layout=contiguous
go run ./cmd/gotorch help
```

## `tokenize` flags

- `--tokenizer`: `byte` (default), `bpe`, `wordpiece`, `unigram`.
- `--text`: required; text to encode and then decode back.
- `--vocab`: vocabulary size for tokenizers trained from the text; default `200`.

The command prints the tokenizer, original text, vocabulary size, token count, IDs, tokens, and the decoded result.

## `dispatch` flags

- `--op`: required; comma-separated operation names, at most 16 distinct names.
- `--dtype`: GoTorch dtype name; default `float32`.
- `--layout`: `contiguous` (default) or `strided`.
- `--preference`: optional backend kind `reference`, `simd`, or `blas`.

The command reports declared backend coverage and structured `problems` codes for unsupported operations, dtypes, layouts, and backends. It executes no kernel and allocates no tensor payload.

## Contracts

- Because the BPE/WordPiece/Unigram tokenizers are trained from the `--text` argument, results are deterministic for the same input.
- `byte` needs no training and uses a 256-byte vocabulary.
- A `--vocab` value too small for a given text may produce a vocabulary smaller than the requested value.
- Argument errors exit with code `2`; encode/decode errors exit with code `1`.
- All commands emit the stable JSON/text envelope from the CLI contract.

## Convert

```bash
go run ./cmd/gotorch --format=json convert --gguf ./model.gguf
```

Inspects GGUF metadata/tensor names with the bounded interop parser and returns a JSON summary.

## Benchmark

```bash
go run ./cmd/gotorch --format=json benchmark --op=add --dtype=float32 --layout=contiguous --size=1024 --iters=100 --warmup=10
```

Runs a bounded CPU microbenchmark for a supported contiguous `add` kernel via the default compute registry.

## Serve

```bash
go run ./cmd/gotorch --format=json serve
```

Returns a structured error: serving is an app-composition boundary (`app/serving`), not a standalone model-serving CLI workflow.

## Limitations

- `convert` currently supports GGUF metadata inspection; broader format conversion requires a concrete contract.
- `benchmark` currently supports bounded contiguous CPU `add` microbenchmarks (float32/float64), not a full benchmark suite.
- `serve` is intentionally not a standalone server command; use `app/serving` composition.
- The CLI command set is still evolving; additive commands follow the published CLI contract.

## See also

- [`data` package](data.md)
- [Root package](root.md)
- [Developer tooling](../../README.md)
