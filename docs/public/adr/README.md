# Architecture decision index

This file is an index only. Each decision has a standalone record in this directory. ADR status is authoritative in those records. These decisions are architectural constraints, not proof that every related capability is implemented.

| ADR | Topic | Decision | Status |
|---|---|---|---|
| [ADR-0001](0001-full-framework-cpu-hybrid-distributed-first.md) | Full framework, hybrid CPU, distributed-first architecture | Full framework scope; Pure Go correctness baseline; optional optimized CPU paths; distributed contracts from the foundation | Accepted |
| [ADR-0002](0002-pure-go-reference-and-optional-optimized-backends.md) | CPU backend strategy | Pure Go reference required; SIMD and BLAS/LAPACK optional and differentially tested | Accepted |
| [ADR-0003](0003-distributed-first-class-but-local-fast-path.md) | Distributed execution | Distributed identity and placement contracts early; local execution remains a low-overhead in-process fast path | Accepted |
| [ADR-0004](0004-context-and-peft-boundaries.md) | Context binding and adapter boundaries | Explicit tape binding and bounded adapter lifecycle | Accepted |
| [ADR-0005](0005-data-contract-boundaries.md) | Data contracts | Copy semantics, bounded readers and explicit ownership | Accepted |
| [ADR-0006](0006-prefetch-cache-and-sources.md) | Prefetch, cache and sources | Bounded workers, deterministic reordering and explicit cache limits | Accepted |
| [ADR-0007](0007-tokenizer-contract-boundaries.md) | Tokenizer contracts | Deterministic encoding, defensive copies and validated assets | Accepted |
| [ADR-0008](0008-extension-boundary.md) | Extension boundary | Metadata-only registration; capabilities never bypass core validation | Accepted |
| [ADR-0009](0009-versioning-and-api-compatibility.md) | Versioning and public API compatibility | Semantic version tags; documented public surface; compatibility classes and change rules | Accepted |
| [ADR-0010](0010-dependency-license-and-supply-chain-policy.md) | Dependency license and supply-chain policy | Recorded module allowlist, retained notices, hash verification and no local overrides | Accepted |
| [ADR-0011](0011-opt-in-gpu-mixed-precision-and-tolerance-policy.md) | Opt-in GPU mixed precision and tolerance policy | Declarative supported dtype set, master weights rules and bounded tolerance policy | Accepted |
| [ADR-0012](0012-opt-in-gpu-backend-selection.md) | Opt-in GPU backend selection and reference path | CUDA device identity as first target; gotorch_gpu build tag; explicit device config; capability declarations are metadata | Accepted |
| [ADR-0013](0013-opt-in-tpu-npu-adapter-selection.md) | Opt-in TPU/NPU adapter selection and reference path | TPU/NPU device identity as targets; gotorch_tpu/gotorch_npu build tags; explicit device config; capability declarations are metadata | Accepted |
| [ADR-0014](0014-go-native-ai-runtime-and-orchestration.md) | Go-native AI runtime and orchestration plane | Add model artifact execution, mapped model residency, bounded agent/RAG workflows and local-first distributed inference while preserving the full framework and Go-native core path | Accepted |
| [ADR-0015](0015-runtime-operations-governance-and-worker-lifecycle.md) | Runtime operations, governance and worker lifecycle | Add verifiable artifact lifecycle, bounded serving optimization, privacy-preserving telemetry, tenant governance and typed worker lifecycle control | Accepted |
| [ADR-0016](0016-polyglot-interoperability-and-optional-backend-adapters.md) | Polyglot interoperability and optional backend adapters | Keep Go-native runtime and Pure Go fallback while defining artifact/protocol boundaries for external Python workflows and optional Rust compute workers | Accepted |
| [ADR-0017](0017-serialized-graph-ir.md) | Serialized Graph IR format | Deterministic JSON envelope with integrity digest, strict decoding, hard input limits, and IR-version rejection rules | Accepted |
| [ADR-0018](0018-extension-operator-registration.md) | Custom operator registration contract | Compile-time namespaced operators with registration-time inference conformance, compute-registry kernel binding, lifecycle hooks, and an explicit no-sandbox trust model | Accepted |
| [ADR-0019](0019-extension-process-isolation.md) | Process isolation boundary for untrusted extension metadata | Separate-process JSON metadata/conformance exchange with bounded argv/stdout/timeout; no in-process untrusted code loading and no OS sandbox claim | Accepted |
| [ADR-0020](0020-extension-permission-license-policy.md) | Extension permission, dependency, and license policy | Additive descriptor permissions/dependencies/license with deny-by-default dangerous-permission policy and load-time license allow/deny checks | Accepted |
| [ADR-0021](0021-universal-artifact-contract.md) | Universal model artifact contract | Content-first artifact identity, deterministic adapter registry, separate capability reporting, and canonical tensor manifests; SafeTensors is the first built-in adapter | Accepted |
| [ADR-0022](0022-decoder-kv-capacity-bucketing.md) | Decoder compile amortization | Bucketed static shapes for incremental KV decode: power-of-two KV capacity specialization, complete attention mask as invocation input, exact-length canonical KV state; symbolic shapes deferred | Accepted |
| [ADR-0023](0023-layer-norm-op-and-matmul-fusion.md) | Layer normalization IR and fusion | First-class `layer_norm` op with validated epsilon, and a rank-2 `layer_norm+matmul` pairwise fusion whose fused node carries epsilon; `nncompile.Builder.LayerNorm` lowers to that op, while `RMSNorm` stays composed | Accepted |
| [ADR-0024](0024-opt-in-flat-c-abi-export.md) | Opt-in flat C ABI export | Bounded ADR-0016 exception: build-tagged c-shared surface (opaque handles, copy semantics, panic containment, mutex-guarded table, untrusted-input limits, evidence-gated platform qualification) for FFI consumers; the core stays zero-CGO | Accepted |
| [ADR-0025](0025-c-abi-v2-dtype-broadcast-graph.md) | C ABI v2: float64, broadcasting, graphs | ABI v2 (20000) supersedes the unreleased v1 surface: dtype-explicit f32/f64 ops with the compute broadcast contract, closed-set graph construction/execution with per-graph compile cache; ADR-0024 non-surface decisions remain in force | Accepted |

## ADR requirements

A new ADR should include: ID, title, status, date, context, constraints, decision, alternatives, consequences, security impact, compatibility and migration notes, and validation evidence.

## Status vocabulary

Proposed, Accepted, Rejected, Deprecated, Superseded. Change a fundamental accepted decision through a superseding ADR rather than silently rewriting its rationale.
