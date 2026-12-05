# ADR-0015: Runtime Operations, Governance and Worker Lifecycle

- **Status:** Accepted
- **Date:** 2026-12-05
- **Decision owners:** GoTorch maintainers

## Context

The Go-native runtime and orchestration design establishes model execution, memory residency, bounded agent/RAG workflows, inference serving and end-to-end qualification. Operating that runtime across changing model artifacts, concurrent workloads, multiple tenants and worker fleets requires additional contracts for artifact trust, serving efficiency, observability, governance and lifecycle control.

These capabilities must extend the existing framework rather than turn GoTorch into a cloud-only inference product. A local Go application must remain able to load a supported model and execute without a remote registry, telemetry collector, controller or cluster manager.

## Constraints

- The required implementation path remains Go-native and CPU-capable with Pure Go as the correctness reference.
- Python, CGo, Rust, C/C++ inference runtimes, Kubernetes and a hosted control plane are not mandatory core dependencies.
- Existing registry, inference, storage, distributed identity and gateway contracts must be audited and reused.
- Remote communication is typed, authenticated, bounded and cancellable; arbitrary remote shell execution is excluded.
- Artifact metadata is untrusted until validated. Model revisions are immutable once published.
- Tenant identity must come from a trusted authentication boundary and be enforced at resource ownership boundaries.
- Telemetry and audit data must be bounded and must not capture prompts, document content, credentials or secrets by default.
- Performance features must preserve reference semantics and have a tested fallback.

## Decision

1. **Versioned artifact lifecycle:** add a local-first model registry contract with immutable revisions, manifests, digest verification, optional signature/trust policy, provenance, compatibility resolution, rollback and safe retention. Remote storage remains an optional provider.
2. **Advanced request scheduling:** extend serving with explicit compatibility groups, bounded admission, fair scheduling, continuous batching, chunked prefill and carefully scoped KV-cache/prefix reuse. A simple local execution path remains available.
3. **Operational observability:** define stable metrics, traces, structured events, diagnostics and SLO examples with bounded cardinality, safe redaction and optional exporters. Runtime operation must not depend on an external telemetry service.
4. **Multi-tenant governance:** apply trusted identity, deny-by-default authorization, quotas, usage metering, cache/data isolation, credential scope and audit consistently across artifacts, sessions, workflows, tools, retrieval and workers.
5. **Worker lifecycle control:** add desired/observed state reconciliation, secure enrollment, capability-aware placement, versioned deployment, drain, rollback, quarantine and recovery through typed APIs. External schedulers may be optional adapters, not prerequisites.
6. **Evidence-based support:** keep each capability planned or experimental until its own correctness, security, platform and operational acceptance gates pass.

## Alternatives considered

- **Depend entirely on an external model-serving stack:** rejected because it would make the Go runtime a wrapper and compromise the Go-native implementation requirement.
- **Require a cloud registry and telemetry platform:** rejected because local-first operation must remain complete.
- **Rebuild a general-purpose container orchestrator:** rejected because GoTorch only needs typed lifecycle management for its own worker and model contracts.
- **Use one global cache and queue for every tenant:** rejected because it creates cross-tenant information and resource-isolation risks.
- **Optimize throughput before establishing measurements:** rejected because improvements without correctness and resource evidence are not reliable.

## Consequences

- The detailed implementation workstreams are maintained in the internal task register and share consistent compatibility and security boundaries.
- Model manifests and registry aliases become versioned compatibility surfaces and require migration/version policies.
- Scheduler changes must integrate with memory admission and preserve a non-batched reference path.
- Observability adds operational value but also consumes resources; sampling, redaction, cardinality and exporter failure behavior are explicit requirements.
- Multi-tenant enforcement crosses package boundaries and must be tested against retrieval, caches, worker routing, memory and credentials.
- Fleet control introduces remote attack surface and therefore requires worker authentication, typed operations, replay resistance, deadlines and audit.
- These decisions do not claim any of the planned capabilities as implemented.

## Security impact

The registry must verify artifacts before activation and prevent unsafe paths or unbounded imports. The scheduler must prevent compatibility confusion and cross-tenant cache reuse. Observability must redact sensitive values and protect diagnostic endpoints. Governance must deny access unless an authenticated principal is authorized. Fleet control must authenticate peers, reject replayed or stale control messages, bound payloads and retries, and avoid arbitrary command execution.

## Compatibility and migration

- Existing public APIs remain unchanged unless a reviewed compatibility decision approves a new surface.
- New manifests, policy documents, telemetry events and deployment descriptions must be versioned and reject unknown mandatory fields.
- Existing local inference must not require registry connectivity, telemetry exporters or a worker controller.
- New scheduler modes, prefix cache and remote providers are opt-in until qualified.
- External platform integrations are adapters around stable GoTorch contracts, not dependencies of core packages.

## Validation evidence

This ADR records an accepted architectural direction only. It does not prove that artifact registry operations, advanced scheduling, observability, multi-tenant governance or fleet orchestration are implemented. Promotion requires the relevant task acceptance criteria, tests, platform evidence and public support documentation.
