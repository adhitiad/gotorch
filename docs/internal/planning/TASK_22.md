# TASK 22 — Multi-Tenant Governance & Resource Accounting

> **Status:** Complete (T22.0-T22.7 done 2026-12-08; evidence in `docs/internal/audit/TASK_22_AUDIT_T22.0.md` sections 3-13)
> **Target branch:** main
> **Target implementation phase:** P26
> **Dependencies:** TASK_13 security/governance; TASK_15 memory admission; TASK_16 tenant-aware retrieval and tool scopes; TASK_17 gateway authentication/isolation; TASK_19 artifact registry; TASK_21 observability and usage telemetry.

## 1. Objective

Provide consistent identity, authorization, quotas, usage accounting and audit across model artifacts, inference sessions, memory, RAG data, tools, queues and remote workers. The system must prevent one tenant's access, cache state or resource use from silently affecting another tenant.

## 2. Scope and security boundaries

- Tenant identity is supplied by a trusted authentication boundary; model-generated text can never establish identity or permissions.
- Authorization is deny-by-default and evaluated at every resource boundary, not only at the HTTP endpoint.
- Quotas use explicit units and distinguish hard limits from advisory budgets.
- Usage accounting distinguishes exact measurements, estimated token counts and derived cost estimates.
- Cross-tenant cache, prefix reuse, vector retrieval and shared state are disabled unless a reviewed isolation policy explicitly allows them.
- This workstream does not implement payments, billing settlement or a commercial SaaS control plane.

## 3. Work breakdown

### T22.0 — Tenant and principal contract audit

- [x] Map current client, worker, workflow, document and gateway identity contracts.
- [x] Define tenant, principal, service identity, resource owner and request context types.
- [x] Specify identity propagation and trust boundaries for local and remote requests.

**Acceptance:** every protected operation has an authenticated principal and an unambiguous tenant/resource scope.

**Evidence:** audit in `docs/internal/audit/TASK_22_AUDIT_T22.0.md`; types and context propagation in `src/identity`; sentinel errors (`ErrUnauthenticated`, `ErrUnauthorized`, `ErrTenantMismatch`) in `src/errs`. The mapped contract is currently fail-open at existing boundaries (empty tenant means wildcard/shared); acceptance is met at contract level only, and enforcement wiring lands in T22.4.

### T22.1 — Unified authorization policy

- [x] Define typed authorization actions and resource attributes for models, artifacts, sessions, documents, tools and workers.
- [x] Support role- and attribute-based policy evaluation with deny-by-default semantics.
- [x] Define policy versioning, decision caching and explicit invalidation/revocation.
- [x] Ensure model output cannot add capabilities or alter a policy decision.

**Acceptance:** unauthorized operations are rejected before reading protected data or allocating expensive resources.

**Evidence:** evaluation engine in `src/authz` (`Engine.AuthorizeContext` is the boundary pattern: require principal, evaluate, then touch data) with tests in `src/authz/authz_test.go`, including `TestModelOutputCannotAddCapabilities`. Wiring existing boundaries (gateway, workflow, RAG, registry) to call the engine lands in T22.4.

### T22.2 — Quotas and resource budgets

- [x] Define per-tenant request, concurrency, token, queue, memory, mapped-storage, KV-cache, document and tool budgets.
- [x] Reserve and release resources transactionally across cancellation and worker failure.
- [x] Define rate-limit windows, burst behavior, over-limit responses and operator overrides.
- [x] Integrate budgets with TASK_15 admission and TASK_20 scheduling.

**Acceptance:** a tenant cannot exceed configured hard limits through concurrent requests, retries or partial failures.

**Evidence:** quota engine in `src/quota` (atomic multi-dimension reservations, gauge/window/token-bucket limits, idempotency keys per tenant, lease TTL sweep, fail-closed operator override via `authz.ActionQuotaOverride`) with tests in `src/quota/quota_test.go` and `manager_test.go`. TASK_15: `Manager.ReserveMemory` composes the tenant `memory_bytes` budget with `memory.Budget` transactionally with full rollback (tested in `src/quota/memory_test.go`). TASK_20: `AdmissionConfig.Quota` wires the same manager into `inference.RequestScheduler.SubmitRequest` (reserve at acceptance, release on every completion path, rollback on queue-push failure), tested in `src/inference/scheduler_tenant_test.go`.

### T22.3 — Usage metering and accounting

- [x] Define versioned usage events for input/output tokens, model time, request count, storage and selected resource measurements.
- [x] Mark values as measured, estimated or derived; include source and measurement interval.
- [x] Make event IDs idempotent for retry/replay and support bounded aggregation.
- [x] Provide export interfaces without introducing a payment processor or mandatory billing vendor.

**Acceptance:** repeated delivery does not double-count usage, and consumers can distinguish exact measurements from estimates.

**Evidence:** `src/metering` defines schema-versioned events (`CurrentSchemaVersion=1`, fixed unit per kind), provenance (`measured`/`estimated`/`derived`) with source and interval on every event, a collector with per-tenant idempotent dedup (identical replay counted once, conflicting replay rejected) and bounded FIFO retention/aggregation, plus vendor-neutral export interfaces (`Exporter`, JSON Lines exporter, aggregate JSONL). Tests in `src/metering/collector_test.go` cover provenance-separated aggregates, concurrent duplicate delivery counted once, and bounded retention. Event producers at gateway/inference/quota boundaries are wiring work in T22.4.

### T22.4 — Cross-layer tenant isolation

- [x] Enforce tenant scope in model registry lookups, workflow state, document stores and vector retrieval.
- [x] Partition queues, session state, KV-cache and prefix-cache keys by tenant/policy scope.
- [x] Define safe shared-model residency without exposing weights, request state or cache contents.
- [x] Test deletion, revocation and tenant offboarding across all persistent stores.

**Acceptance:** negative isolation tests prove one tenant cannot read or reuse another tenant's protected data or request state.

**Evidence:** enforcement wired at every audited boundary (details and residuals in `docs/internal/audit/TASK_22_AUDIT_T22.0.md` section 10): registry owner-scoped lookup/resolve/list/publish plus persisted `RemoveTenant`; RAG store principal checks and retriever tenant filter injection/post-filter; workflow resume derives tenant from the principal (state-adoption hole closed for authenticated calls), checkpoint store checks plus `DeleteTenant`, tool tenant/effective-tenant and per-tenant rate buckets; generation `Proven()` requires tenant and `Generator` dispatches keyed reuse fail-safe; inference scheduler idempotency/result state namespaced per tenant and quota wired into admission; gateway principal bridge plus tenant-partitioned affinity, idempotency, fair-queue and embed-batcher keys. Offboarding covers registry, checkpoints, quota (`ForgetTenant`), metering (`ForgetTenant`) and authz cache (`InvalidateTenant`). Negative tests: `src/registry/tenant_test.go`, `src/rag/tenant_test.go`, `src/workflow/tenant_test.go`, `src/generation/tenant_test.go`, `src/inference/scheduler_tenant_test.go`, `src/gateway/tenant_test.go`. Mode without a principal remains the trusted local in-process mode with legacy behavior; enforcement is fail-closed as soon as an authenticated principal is present.

### T22.5 — Credentials and scoped service identity

- [x] Define credential-provider interfaces and scoped worker/tool credentials.
- [x] Support rotation, expiration, revocation and least-privilege access.
- [x] Keep secret values out of manifests, telemetry, errors and persisted workflow checkpoints.
- [x] Keep external secret managers optional adapters.

**Acceptance:** revoked or expired credentials cannot continue to invoke protected operations, and no secret is written to ordinary logs.

**Evidence:** `src/credential` provides `Provider`/`Manager` interfaces (external secret managers are optional adapters behind them, no vendor SDK), scoped API-key/service/tool credentials with explicit authz actions and tool secret scopes, hash-only constant-time verification, rotation with overlap window, expiry/not-before, and permanent revocation rejecting current and previous secrets. Secrets are redacted in `String`/`GoString`/JSON and never appear in errors; workflow checkpoint types carry no credential fields. `ToolRegistry.Invoke` enforces scoped tool/service credentials before running a handler. Tests in `src/credential/credential_test.go` and `src/workflow/tenant_test.go`. Residual follow-up: gateway client-key and worker-token stores keep their existing rotation/expiry until adopted onto this provider.

### T22.6 — Audit and policy operations

- [x] Emit structured authorization, quota, artifact-access and administrative audit events.
- [x] Define retention, integrity and export semantics for audit records.
- [x] Provide explainable policy-decision diagnostics that do not reveal protected data.
- [x] Document incident response and tenant deletion procedures.

**Acceptance:** privileged actions and policy decisions can be reconstructed from bounded, integrity-checked audit records.

**Evidence:** `src/audit` provides a bounded FIFO store with hash-chain integrity (anchor-verifiable retained suffix, `Verify`, `Head` anchoring), idempotent append by event ID, filtered queries and JSONL export. Emitters are wired: authz engine decisions (including cache hits), quota exceeded events, credential lifecycle events (issue/register/rotate/revoke including `RevokeTenant`), and the gateway audit sink bridged via `GatewayAuditSink`. `ExplainDecision` renders policy decisions from fixed reason text plus version/rule only. Incident-response and tenant-deletion procedures are documented in `docs/internal/audit/TASK_22_AUDIT_T22.0.md` sections 12.3-12.4. Tests cover tamper/deletion detection, retention anchoring, export, and each recorder wiring.

### T22.7 — Abuse, fairness and compliance verification

- [x] Test noisy-neighbor workloads, quota races, retry storms, cache isolation and revocation.
- [x] Add race, fuzz, fault-injection and multi-tenant integration tests.
- [x] Verify that accounting and telemetry do not expose prompts, document content or credentials.
- [x] Publish a tenant-isolation and resource-governance matrix.

**Acceptance:** tenant security, quota enforcement and audit guarantees are supported by repeatable adversarial tests.

**Evidence:** adversarial suite in `src/audit/integration_t22_test.go` (end-to-end two-tenant scenario: scoped credentials, authz allow/deny, noisy-neighbor quota isolation, metering dedup, tenant revocation, verified audit chain, secret-free exports), plus per-package tests for quota races/retry storms (`src/quota`), prefix-cache content isolation (`src/generation`), tool revocation (`src/workflow`), fuzz targets for metering events, audit records and credential authentication (`FuzzEventJSON`, `FuzzAuditRecordJSON`, `FuzzAuthenticateSecret`), and fault-injection coverage (lease expiry sweep, memory-budget rollback, audit tamper/deletion detection, cancelled contexts). Accounting/telemetry content-freedom is locked by structural field checks plus redaction tests. The public matrix is published at `docs/public/guides/TENANT_GOVERNANCE.md`.

## 4. Dependencies and downstream mapping

The gateway and agent workflow provide request and tool boundaries; the registry provides artifact ownership; the scheduler and memory manager enforce resource budgets. Fleet orchestration consumes tenant-aware worker identity and policy decisions but may not bypass them.

## 5. Definition of Done

- [x] Identity and authorization contracts are consistent across local and remote operations.
- [x] Hard quotas cover request, memory, cache, storage and tool resource dimensions.
- [x] Usage events are idempotent and clearly label measurements versus estimates.
- [x] Tenant isolation covers retrieval, sessions, queues, memory and caches.
- [x] Credential revocation and audit guarantees pass negative security tests.
- [x] Public documentation states the exact guarantees and remaining limitations.

**Guardrail:** a tenant ID in a request body is not authentication. Tenant boundaries must be derived from a trusted principal and enforced again at the resource owner.
