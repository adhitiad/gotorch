# Architecture review

This page records the final architecture review of the shipped module boundaries. It states what was checked, the result and the residual limits. It does not replace the per-package contracts in [architecture](ARCHITECTURE.md) or the status details in [known limitations](KNOWN_LIMITATIONS.md).

## Review scope

- Repository layout: reusable packages under `src/`, executables under `cmd/`, application composition under `app/` and the small root facade.
- Dependency direction: framework packages versus concrete SIMD, BLAS and transport implementations.
- Core portability: default build without CGo or vendor SDKs.
- Runtime boundaries: local execution, scheduler, memory ownership, compiler and distributed components.
- External surfaces: module dependencies, optional native libraries, CLI, serialization formats and extensions.

## Findings

| Boundary | Expected rule | Result |
|---|---|---|
| Package layout | Framework code lives under `src/`; only `package main` entry points live under `cmd/`; root package stays a facade. | Conforms. The published API references describe contracts under `src/`; the root exposes the version facade. |
| Core dependencies | Core builds without CGo and without mandatory GPU/CUDA/DirectML/vendor SDKs. | Conforms. The default build uses the Pure Go reference backend; optional accelerated paths require explicit build tags or runtime configuration. |
| Compute backends | Framework packages depend on kernel contracts, not concrete backends; optimized kernels retain a Pure Go reference and differential tests. | Conforms for the documented kernels. SIMD remains experimental and opt-in; OpenBLAS is limited to the documented CBLAS GEMM subset. |
| Local versus distributed | Ordinary tensor operations must not open network connections; transport stays behind explicit wiring. | Conforms in the reviewed source. The local `CollectiveEngine` is a single-process simulation and `NetworkCollectiveEngine` runs real collectives over a caller-provided transport (multi-process loopback-tested); deployments supply authenticated transport and membership, and independent-physical-host qualification remains open (TASK_31). |
| Scheduler and memory | Concurrency is bounded; queues and payloads are limited; cancellation is honored at safe boundaries. | Conforms to the published contracts. Specific worker counts and dispatch heuristics are not API. |
| Compiler and graph | Compiler targets runtime and kernel contracts; graph validation checks identity, registration and cycles before execution. | Conforms to the published graph contract. Graph identifiers are process-local. |
| Model and extension boundaries | Parsers validate untrusted files before allocation; extension declarations cannot bypass core validation. | Conforms to [security review](SECURITY_REVIEW.md) and [extension policy](EXTENSION_POLICY.md). |
| Dependency graph | Only recorded modules may appear; licenses and hashes must match the published inventory. | Conforms. See [dependency inventory](DEPENDENCIES.md) and [supply-chain policy](SUPPLY_CHAIN.md). |
| Release inputs | A tag is verified natively on all supported targets before artifacts are built. | Defined and enforced by the shared release verification and release workflow; see [release engineering](RELEASE_ENGINEERING.md). |

## Evidence commands

The following checks are part of native verification and record the architecture claims above:

```bash
go list ./...
go list -m -f '{{if and (not .Indirect) .Version}}{{.Path}} {{.Version}}{{end}}' all
go list -deps -f '{{if not .Standard}}{{.ImportPath}}{{end}}' ./...
go list -tags=gotorch_blas -deps -f '{{if not .Standard}}{{.ImportPath}}{{end}}' ./...
CGO_ENABLED=0 go build ./...
CGO_ENABLED=0 GOOS=windows GOARCH=amd64 go build ./...
CGO_ENABLED=0 GOOS=linux GOARCH=amd64 go build ./...
CGO_ENABLED=0 GOOS=linux GOARCH=arm64 go build ./...
```

`go list -deps` output must contain only GoTorch packages and the two recorded module paths. A new non-standard import fails the supply-chain check. Native execution on Linux targets is provided by the CI matrix; a local cross-build is only a compile check.

## Consequences and residual limits

- No new core dependency or mandatory native library was introduced by this review.
- The stale implementation statement in [architecture](ARCHITECTURE.md) was corrected to point at executable compatibility matrices rather than package presence.
- GPU, full LAPACK coverage, cross-process collective verification, binary signing and stable `v1` compatibility remain outside the current contract; see [known limitations](KNOWN_LIMITATIONS.md).
- Architecture conformance is rechecked whenever a new dependency, kernel backend, transport, serialization format or executable is added.

See [versioning and public API compatibility](API_STABILITY.md), [support policy](SUPPORT_POLICY.md) and [ADR-0010](../adr/0010-dependency-license-and-supply-chain-policy.md).
