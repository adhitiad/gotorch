# `cmd/gotorch-cabi` executable

> Status: `Experimental` · Path: `cmd/gotorch-cabi/main.go`

## Summary

The opt-in flat C ABI shared library target for GoTorch (ADR-0024; v2 per
ADR-0025). This is a build artifact, not a CLI: building it produces
`gotorch_cabi.dll`/`.so` plus a generated C header for FFI consumers (C,
C++, Python ctypes/cffi, C# P/Invoke, Rust). All logic lives in the pure-Go
`cabi` package; this command is a thin cgo `//export` shim with panic
containment and bounds-checked conversion of untrusted C input at every
boundary. Without the build tag it compiles as a no-op stub, so
`go build ./...` never requires a C toolchain.

## Usage

```bash
# Requires CGo + a C toolchain (gcc/clang/zig cc); the core stays zero-CGO.
go build -tags gotorch_cabi -buildmode=c-shared -o gotorch_cabi ./cmd/gotorch-cabi
# Stable consumer contract: src/cabi/gotorch.h (ABI version 20000)
# Linux qualification: the cabi-export CI job (AMD64 + ARM64)
```

## Contracts

- v2 surface: tensor lifecycle (f32/f64), broadcasting elementwise ops,
  rank-2 matmul, graph construction + execution with a per-graph compile
  cache, and the closed `GT_OP_*` op-code set.
- Every export returns `GT_OK`/negative codes, or a `0` handle on failure;
  panics become `GT_ERR_PANIC` and never cross the ABI; C input is
  bounds-validated before allocation.
- Without the tag, the command builds as a no-op stub — the default build
  graph remains zero-CGO.

## Limitations

- Not runnable as a CLI (`main` is a no-op); it exists to be linked.
- float32/float64 only; no graph constants/attributes; no cancellation.
- Linux support is qualified only after the first green run of the
  `cabi-export` CI job (not yet qualified at the time of writing).

## See also

- [`cabi` package](cabi.md)
- [Polyglot interoperability guide](../../guides/POLYGLOT_INTEROPERABILITY.md)
- [ADR-0024](../../adr/0024-opt-in-flat-c-abi-export.md) · [ADR-0025](../../adr/0025-c-abi-v2-dtype-broadcast-graph.md)