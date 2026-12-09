# CLI contract

## Scope

`cmd/gotorch` is the reference executable for the stable command-line contract. Reusable formatting and command metadata live in `src/cli`; command handlers live in `cmd/gotorch`. This document defines command groups, global flags, output envelopes, error codes and exit codes.

## Command groups

Names are lowercase ASCII letters, digits and hyphens, start with a letter and are at most 64 bytes. Lookup is exact; aliases are not accepted. The registered groups are `core`, `data`, `inspect`, `profile` and `registry`. A registry holds at most 16 groups and 64 commands. Duplicate names are rejected; names and groups are sorted.

`help` is available as a command and through `-h`/`--help`. Adding a group or command is additive and requires this document and the localized command guides to be updated in the same change.

## Dispatch inspection

```text
gotorch dispatch --op=<name>[,<name>...] [--dtype=float32] [--layout=contiguous|strided] [--preference=reference|simd|blas]
```

`dispatch` reports declared CPU backend compatibility without executing a kernel or allocating tensor payload. `--op` is required, duplicate names are dropped, and at most 16 distinct operations are accepted. `--dtype` accepts any GoTorch dtype name; `--layout` accepts `contiguous` or `strided`; `--preference` reorders registered backends for selection.

An operation, dtype, or layout that is not declared in the CPU coverage matrix produces a successful envelope whose `data.problems` carries a stable code (`unsupported_operation`, `unsupported_dtype`, `unsupported_layout`, or `unsupported_backend`). Automation should read those codes instead of treating an unsupported path as a usage error. Malformed flags remain `invalid_argument`. The report is a declaration snapshot for the running binary, not hardware proof; concrete shape-level dispatch stays in `compute.Registry.Explain` and compiled `ExecutionPlan.Explain`.

## Global flags

```text
go run ./cmd/gotorch [--format=text|json] [--help] <command> [command flags]
```
Global flags must appear before the command name. `--` ends global parsing. `--format` accepts `text` (default) or `json`, case-insensitively. An unknown global flag, a missing value or an unsupported format is an argument error. Because the format itself may be invalid, those failures use the default text envelope on stderr.

## Output envelope

Every command emits exactly one envelope. JSON is a single deterministic line ending with a newline. Text output writes `schema_version`, `command` and `status`, followed by either `error.code`/`error.message` or an indented `data` block.

```json
{"schema_version":1,"command":"version","status":"ok","data":{"version":"0.2.5"}}
```
```json
{"schema_version":1,"command":"missing","status":"error","error":{"code":"unknown_command","message":"unknown command \"missing\""}}
```
`schema_version` is `1`. A successful envelope has no `error` field; a failed envelope has no `data` field. `cli.Envelope.Validate` checks this before any bytes are written.

## Error and exit codes

| Code | Meaning |
|---|---|
| `invalid_argument` | A flag, format or argument is malformed |
| `unknown_command` | The requested command is not registered |
| `execution_failed` | A command handler failed |

Exit status `0` means success and `2` means a usage error. JSON envelopes go to stdout; text error envelopes go to stderr. Adding an optional JSON field requires a schema-version decision and an update to this contract.

## Verification

```bash
go test ./cmd/gotorch ./src/cli -count=1
go run ./cmd/gotorch help
```