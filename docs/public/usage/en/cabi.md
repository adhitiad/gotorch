# cabi package

> Status: `Experimental` · Import: `github.com/adhitiad/gotorch/src/cabi` · Language: English

## Summary

The pure-Go core of GoTorch's opt-in flat C ABI FFI export (ADR-0024; v2
surface per ADR-0025): a mutex-guarded opaque handle table for tensors,
graphs, and graph values; error codes plus a last-error store; float32 and
float64 tensor lifecycles; broadcasting elementwise ops and rank-2 matmul on
the Pure Go reference backend; and graph construction/execution with a
per-graph compile cache. The package itself is zero-CGO — the cgo shim
(`cmd/gotorch-cabi`, build tag `gotorch_cabi`) is a separate opt-in build
target.

## Usage

```bash
go doc github.com/adhitiad/gotorch/src/cabi
go test ./src/cabi -count=1
# The shared library is built separately (requires a C toolchain):
go build -tags gotorch_cabi -buildmode=c-shared -o gotorch_cabi ./cmd/gotorch-cabi
```

## Contract

- Handles are opaque `uint64`; `0` means null/failure. Every non-zero handle
  is owned by the caller and must be freed exactly once via `TensorFree`
  (tensors and graphs); graph value handles die with their graph and reject
  direct free. Double-free/use-after-free returns `GT_ERR_INVALID_HANDLE`
  without crashing.
- All buffer data is copied across the ABI boundary (no aliasing, no shared
  memory). Graph execute borrows input tensors for the duration of the
  synchronous call and internally closes intermediate produced tensors after
  output extraction.
- Error codes are `GT_OK`/negative `GT_ERR_*` (including
  `GT_ERR_DTYPE_MISMATCH`); `SetLastError`/`RecordPanic`/`LastErrorSnapshot`
  back the shim's panic containment — a Go panic never crosses the ABI.
- Untrusted C input is bounds-validated before allocation: element counts
  (`MaxTensorElements` = 2^28), shape rank (`MaxShapeRank` = 32), graph
  node/value counts (`MaxGraphNodes`/`MaxGraphValues`), and graph name
  length (`MaxGraphNameBytes` = 1024).
- Ops run on the Pure Go reference backend: portable, deterministic, and
  concurrency-safe; v2 supports float32/float64 only.
- Graph executes compile once per graph handle (plan + executor + registry
  are cached); any mutation invalidates the cache; executes on one graph are
  serialized internally, while distinct graphs may run concurrently.
- The default build graph (`go build ./...`, `CGO_ENABLED=0`) includes this
  package unchanged — a C toolchain is required only for the tagged shim.

## Limitations

- v2 surface only: no float16/bfloat16/integer dtypes, no matmul broadcast,
  no graph constants or node attributes, graph compile at `MaxWorkers=1`
  without slot reuse, no cancellation/timeout, and no GPU-backed kernels.

## Verification

```bash
go test ./src/cabi -count=1
CGO_ENABLED=0 go build ./...
```

## See also

- [Polyglot interoperability guide](../../guides/POLYGLOT_INTEROPERABILITY.md) · [`cmd/gotorch-cabi` executable](cmd-gotorch-cabi.md) · [`compute` package](compute.md) · [`compiler` package](compiler.md)