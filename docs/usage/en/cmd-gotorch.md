# `cmd/gotorch` executable

> Status: `Implemented` · Path: `cmd/gotorch/main.go` · Phase: P6 (data engine)

## Summary

A small CLI for trying tokenizers and showing a summary of the `data` package. Available commands: `version`, `tokenize`, `help`.

## Usage

```bash
go run ./cmd/gotorch version
go run ./cmd/gotorch tokenize --tokenizer=byte --text="halo dunia"
go run ./cmd/gotorch tokenize --tokenizer=bpe --text="hello world" --vocab=200
go run ./cmd/gotorch tokenize --tokenizer=wordpiece --text="hello world" --vocab=200
go run ./cmd/gotorch tokenize --tokenizer=unigram --text="hello world" --vocab=200
go run ./cmd/gotorch help
```

## `tokenize` flags

- `--tokenizer`: `byte` (default), `bpe`, `wordpiece`, `unigram`.
- `--text`: required; text to encode and then decode back.
- `--vocab`: vocabulary size for tokenizers trained from the text; default `200`.

The command prints the tokenizer, original text, vocabulary size, token count, IDs, tokens, and the decoded result.

## Contracts

- Because the BPE/WordPiece/Unigram tokenizers are trained from the `--text` argument, results are deterministic for the same input.
- `byte` needs no training and uses a 256-byte vocabulary.
- A `--vocab` value too small for a given text may produce a vocabulary smaller than the requested value.
- Argument errors exit with code `2`; encode/decode errors exit with code `1`.

## Limitations

- This is a demo CLI, not a production CLI; there is no JSON output, model subcommand, or file option yet.
- It does not load datasets from disk and does not use `src/inference`.
- No P12 task yet defines a stable CLI command group; this interface may change.

## See also

- [`data` package](data.md)
- [Root package](root.md)
- [P12 task list](../../TASK.md#p12--ecosystem--tooling)
