# Architecture Decision Index

This file is an index only. The full decision record is stored as an individual ADR under `docs/adr/`. ADR status is authoritative in those files. These decisions are architectural constraints, not proof that all related runtime capabilities exist.

| ADR | Topic | Decision | Status |
|---|---|---|---|
| [ADR-0001](adr/0001-full-framework-cpu-hybrid-distributed-first.md) | Full framework, hybrid CPU, distributed-first architecture | Full framework scope; Pure Go correctness baseline; optional optimized CPU paths; distributed contracts from the foundation | Accepted |
| [ADR-0002](adr/0002-pure-go-reference-and-optional-optimized-backends.md) | CPU backend strategy | Pure Go required reference; SIMD and BLAS/LAPACK optional and differentially tested | Accepted |
| [ADR-0003](adr/0003-distributed-first-class-but-local-fast-path.md) | Distributed execution | Distributed identity/placement contracts early; local execution remains a low-overhead in-process fast path | Accepted |
| [ADR-0004](adr/0004-explicit-accelerator-device-selection.md) | Optional accelerator selection | Explicit device/capability requests only; no implicit device, no silent CPU fallback, no vendor SDK in core | Accepted |
| [ADR-0005](adr/0005-tensor-placement-transfer-and-pure-go-fallback.md) | Placement, transfer and fallback | Caller/adapter ownership, explicit transfer directions, validated receipts, and Pure Go fallback only when requested for host-to-device | Accepted |
| [ADR-0006](adr/0006-opt-in-accelerator-backend-registration-and-discovery.md) | Backend registration and discovery | Explicit non-global registry, `gotorch_*` build-tag opt-in, runtime-target filtering, bounded and validated provider output | Accepted |
| [ADR-0007](adr/0007-accelerator-coverage-matrix-and-numerical-parity.md) | Coverage matrix and numerical parity | Per-operator/dtype declarations, bounded absolute/relative/ULP tolerances, exact-only integer/bool comparison | Accepted |
| [ADR-0008](adr/0008-accelerator-bounded-resources-timeouts-and-error-taxonomy.md) | Bounded resources, timeouts and errors | Explicit budgets, mandatory capped timeout, classified errors with `errors.Is`/`errors.As` | Accepted |

## ADR requirements

A new ADR should include: ID, title, status, date, context, constraints, decision, alternatives, consequences, security impact, compatibility/migration and validation evidence.

## Status vocabulary

Proposed, Accepted, Rejected, Deprecated, Superseded. Change a fundamental accepted decision through a superseding ADR rather than silently rewriting its rationale.
