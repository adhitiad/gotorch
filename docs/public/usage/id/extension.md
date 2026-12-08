# extension guide

> Status: `Implemented` · Import: `github.com/adhitiad/gotorch/src/extension` · Language: Bahasa Indonesia

## Summary

Compile-time descriptor registry with declared capabilities and defensive clones.

## Usage

```bash
go doc github.com/adhitiad/gotorch/src/extension
go test ./src/extension -count=1
```

## Contract

Names are unique. Metadata is bounded and cannot contain credentials. Resolve checks declared capabilities and API compatibility.

`OperatorRegistry` adds the Experimental custom operator contract from ADR-0018. Operators must be namespaced under the owning extension, declare a closed dtype set and the reference backend, and provide at least one conformance example. Registration validates the descriptor and runs the pure `Infer` hook for every example; output arity, dtype and shape must match, and hook errors or panics fail registration with `ErrOperatorConformance`/`ErrOperatorInference`. Kernel binding only accepts declared backend kinds and delegates selection to `compute.Registry`. `Init`/`Close` hooks run in order with rollback; registration is frozen after `Init`.

`CurrentCompatibility()` publishes the runtime matrix, including `ProcessIsolation=false` and the trust model. `RunConformance` returns a structured report without calling lifecycle hooks. In-process registration is not an OS sandbox for untrusted code. For untrusted third-party extensions, use `ExecRunner` with `DescribeProcess`/`ConformanceProcess` to exchange bounded JSON metadata/conformance in a separate process (no shell, bounded output/timeout); do not load untrusted code in-process. Descriptors may also declare `license`, dangerous `permissions`, and `dependencies`; `RegisterWithPolicy` enforces load-time allow/deny checks (default denies declared dangerous permissions).

## Verification

```bash
go test ./src/extension -count=1
```

## See also

- `cli`, `registry`
- [Public documentation index](../../README.md)
