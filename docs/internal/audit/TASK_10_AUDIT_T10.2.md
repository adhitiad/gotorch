# TASK_10 T10.2 audit — CLI and inspection experience (dispatch slice)

Date: 2026-12-08
Status: T10.2 items 3 and 4 implemented and verified; items 1 and 5 remain open.

## 1. Scope

This slice closes two T10.2 checklist items:

- inspectable backend/runtime/model compatibility snapshots;
- structured diagnostics for unsupported model/operator/backend paths.

It deliberately does not invent `convert`, `benchmark`, or `serve` CLI contracts, and it does not claim a manual Linux interactive smoke test from a Windows session.

## 2. Shipped surface

### `src/inspect`

`inspect.Dispatch(inspect.DispatchConfig) (inspect.DispatchSnapshot, error)`:

- takes one to `inspect.MaxDispatchProbes` queries, each an operation/dtype/layout triple;
- reads `compute.DefaultCPUCoverage()` and the registered backends of `compute.NewDefaultCPURegistry()`;
- reports, per probe, every registered backend with its declared coverage status
  (`unsupported`, `reference`, `experimental`, `parity-verified`), whether the entry
  was declared explicitly, eligibility, and selection;
- reports `Preference` (echoed requested backend kind), the interop compatibility
  matrix, and aggregated structured problems;
- allocates no tensor payload, executes no kernel, and does not mutate global state.

Stable problem codes:

| Code | Meaning |
|---|---|
| `unsupported_operation` | operation is absent from the CPU coverage matrix |
| `unsupported_dtype` | operation is declared, but not for the requested dtype |
| `unsupported_layout` | operation and dtype are declared, but not for the requested layout |
| `unsupported_backend` | the combination is declared, but no registered backend is eligible |

Contract boundary: the snapshot reports declarations for the running binary. It is
not hardware proof, and it does not replace shape-level selection in
`compute.Registry.Explain`, `compiler.ExecutionPlan.Explain`, or the compute/compiler
fallback reason fields.

### `cmd/gotorch`

New command in the `inspect` group:

```text
gotorch dispatch --op=<name>[,<name>...] [--dtype=float32] [--layout=contiguous|strided] [--preference=reference|simd|blas]
```

- `--op` is required; duplicate names are dropped; at most 16 distinct names.
- Unsupported operation/dtype/layout paths return a successful envelope with
  `data.problems` codes so automation can inspect them instead of treating them as
  usage errors.
- Malformed flags still return `invalid_argument` and exit status `2`.

## 3. Files changed

- `src/inspect/dispatch.go` — snapshot API and classification.
- `src/inspect/dispatch_test.go`, `src/inspect/dispatch_internal_test.go` — external
  contract tests plus preference/fallback unit tests.
- `src/inspect/inspect.go` — closed diagnostic-code constants.
- `cmd/gotorch/dispatch.go`, `cmd/gotorch/dispatch_test.go` — CLI handler and tests.
- `cmd/gotorch/main.go`, `cmd/gotorch/main_test.go` — command registration and help
  group count.
- `docs/public/guides/CLI_CONTRACT.md` — dispatch contract.
- `docs/public/usage/{en,id,jp,zh}/inspect.md` — `Dispatch` contract.
- `docs/public/usage/{en,id,jp,zh}/cmd-gotorch.md` — current command list and flags.
- `docs/internal/planning/TASK_10.md` — T10.2 items 3 and 4 ticked with evidence.

## 4. Verification

| Check | Command | Result |
|---|---|---|
| Focused tests | `go test ./src/inspect ./cmd/gotorch -count=1` | PASS |
| Full tests | `go test ./... -count=1` | PASS |
| Race (touched packages) | `CC=gcc CXX=g++ go test -race ./src/inspect ./cmd/gotorch -count=1` | PASS |
| Vet | `go vet ./...` | PASS |
| Cross-build | `GOOS=windows/linux amd64`, `linux/arm64`, `CGO_ENABLED=0` | PASS |
| Docs | `powershell -NoProfile -ExecutionPolicy Bypass -File .github/scripts/validate-docs.ps1` | PASS |
| Formatting | `gofmt -l .` | clean |

Manual Windows smoke confirmed JSON envelopes for a supported operation, an
unsupported operation, an unsupported dtype, and an unsupported layout.

## 5. Remaining T10.2 gaps

- Item 1: unified `convert`, `benchmark`, and `serve` commands have no concrete
  contract yet; `serve` remains `app/serving` composition.
- Item 5: Linux behavior is covered by CI build/test/vet/race jobs, but no manual
  interactive Linux smoke was performed in this session.
- Acceptance remains partially met until every command has a complete valid/invalid
  matrix and the missing command contracts exist.

## 6. Compatibility and security notes

- The change is additive: new package API, new CLI command, new public guide section.
- No tensor data, model weights, credentials, or filesystem paths are included in the
  snapshot; inputs are validated before registry construction.
- Coverage metadata is declaration-level and is not presented as hardware capability
  or benchmark evidence.
