# Dependency and license inventory

This page records the module dependencies of `github.com/adhitiad/gotorch`, their licenses and the checks applied to them. It is the published counterpart of the repository's supply-chain verification. The Go standard library is not vendored and is not listed as a module dependency.

## Module dependencies

| Module | Version | License | Purpose | Use |
|---|---|---|---|---|
| `github.com/ebitengine/purego` | `v0.11.3` | Apache-2.0 | Dynamic loading of an optional OpenBLAS shared library on Linux and Windows | Direct requirement; imported only by the `-tags=gotorch_blas` build |
| `golang.org/x/sys` | `v0.50.0` | BSD-3-Clause | Runtime CPU feature detection on AMD64/ARM64 and Windows symbol lookup for the optional adapter | Direct requirement in default and tagged builds |

There are no other modules in `go list -m all`. The module graph has no transitive third-party modules at this version. The repository license is [MIT](../../LICENSE); dependency notices are retained rather than replaced by that license.

`purego` distributes an `Apache License 2.0` file and no separate `NOTICE` file. `golang.org/x/sys` distributes the Go Authors' 3-clause BSD license. Both are permissive and compatible with distribution of the MIT-licensed module when their notices are retained. This inventory is not legal advice.

## Recorded hashes

The module hashes below are the authoritative values in `go.sum`:

```text
github.com/ebitengine/purego v0.11.3 h1:OB+JLpdm7ioymhyA+6s5kbb/uOuYycAgL8NNTFc5MLg=
github.com/ebitengine/purego v0.11.3/go.mod h1:DCHPP08djqhNSoTfImcnHYQRZmd0qhakvrozqaEYhGQ=
golang.org/x/sys v0.50.0 h1:dkKZEFTEKaLr1sjhs0WiKqoi8Jj5nHbS3Njmx1UoMJs=
golang.org/x/sys v0.50.0/go.mod h1:hNLxWAXmnKAxqDtdwIYC4bM9oQPEecfsnNMuSxOs3og=
```

The license-file hashes below identify the reviewed license texts in the module cache:

```text
b40930bbcf80744c86c46a12bc9da056641d722716c378f5659b9e555ef833e1  purego/LICENSE
911f8f5782931320f5b8d1160a76365b83aea6447ee6c04fa6d5591467db9dad  x/sys/LICENSE
```

## Optional external components

- OpenBLAS or a compatible shared library is user-supplied. It is not vendored, downloaded or shipped in release artifacts. The host administrator is responsible for its license, provenance and thread configuration.
- The optional adapter requires CBLAS GEMM plus OpenBLAS thread getter/setter symbols. Missing symbols produce an explicit constructor error; the default build has no dynamic-library dependency and does not search the host.
- SIMD uses Go's experimental `simd` APIs. It is enabled only with `GOEXPERIMENT=simd` and never appears as a public GoTorch type.

## Dependency rules

- A direct dependency is added only when a documentable contract needs it and a Pure Go fallback remains available.
- Licenses must be permissive and allow redistribution with retained notices. Copyleft or source-available licenses require an explicit architecture decision before adoption.
- Versions are pinned in `go.mod`; both module and `/go.mod` hashes are committed in `go.sum`.
- `replace` and `exclude` directives are not used. A release checkout must resolve exactly the recorded module graph.
- Every direct dependency and license must be listed on this page in the same change that modifies `go.mod` or `go.sum`.
- `.github/scripts/verify-supply-chain.ps1` enforces the direct-module allowlist, license hashes, `go.sum` entries, module verification and import boundary. It is run by release verification and CI; see [supply-chain policy](SUPPLY_CHAIN.md).

## Review evidence

Run the check locally from a clean checkout:

```powershell
powershell -NoProfile -File .github/scripts/verify-supply-chain.ps1
```

The check reports the number of direct modules and verified license files. Release artifacts additionally include `SOURCE_SHA256SUMS`, which covers `go.mod`, `go.sum` and the tracked source tree at the tagged commit; see [release engineering](RELEASE_ENGINEERING.md).
