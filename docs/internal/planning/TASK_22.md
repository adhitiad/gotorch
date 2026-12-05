# TASK 22 — Multi-Tenant Governance & Resource Accounting

> **Status:** Planned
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

- [ ] Map current client, worker, workflow, document and gateway identity contracts.
- [ ] Define tenant, principal, service identity, resource owner and request context types.
- [ ] Specify identity propagation and trust boundaries for local and remote requests.

**Acceptance:** every protected operation has an authenticated principal and an unambiguous tenant/resource scope.

### T22.1 — Unified authorization policy

- [ ] Define typed authorization actions and resource attributes for models, artifacts, sessions, documents, tools and workers.
- [ ] Support role- and attribute-based policy evaluation with deny-by-default semantics.
- [ ] Define policy versioning, decision caching and explicit invalidation/revocation.
- [ ] Ensure model output cannot add capabilities or alter a policy decision.

**Acceptance:** unauthorized operations are rejected before reading protected data or allocating expensive resources.

### T22.2 — Quotas and resource budgets

- [ ] Define per-tenant request, concurrency, token, queue, memory, mapped-storage, KV-cache, document and tool budgets.
- [ ] Reserve and release resources transactionally across cancellation and worker failure.
- [ ] Define rate-limit windows, burst behavior, over-limit responses and operator overrides.
- [ ] Integrate budgets with TASK_15 admission and TASK_20 scheduling.

**Acceptance:** a tenant cannot exceed configured hard limits through concurrent requests, retries or partial failures.

### T22.3 — Usage metering and accounting

- [ ] Define versioned usage events for input/output tokens, model time, request count, storage and selected resource measurements.
- [ ] Mark values as measured, estimated or derived; include source and measurement interval.
- [ ] Make event IDs idempotent for retry/replay and support bounded aggregation.
- [ ] Provide export interfaces without introducing a payment processor or mandatory billing vendor.

**Acceptance:** repeated delivery does not double-count usage, and consumers can distinguish exact measurements from estimates.

### T22.4 — Cross-layer tenant isolation

- [ ] Enforce tenant scope in model registry lookups, workflow state, document stores and vector retrieval.
- [ ] Partition queues, session state, KV-cache and prefix-cache keys by tenant/policy scope.
- [ ] Define safe shared-model residency without exposing weights, request state or cache contents.
- [ ] Test deletion, revocation and tenant offboarding across all persistent stores.

**Acceptance:** negative isolation tests prove one tenant cannot read or reuse another tenant's protected data or request state.

### T22.5 — Credentials and scoped service identity

- [ ] Define credential-provider interfaces and scoped worker/tool credentials.
- [ ] Support rotation, expiration, revocation and least-privilege access.
- [ ] Keep secret values out of manifests, telemetry, errors and persisted workflow checkpoints.
- [ ] Keep external secret managers optional adapters.

**Acceptance:** revoked or expired credentials cannot continue to invoke protected operations, and no secret is written to ordinary logs.

### T22.6 — Audit and policy operations

- [ ] Emit structured authorization, quota, artifact-access and administrative audit events.
- [ ] Define retention, integrity and export semantics for audit records.
- [ ] Provide explainable policy-decision diagnostics that do not reveal protected data.
- [ ] Document incident response and tenant deletion procedures.

**Acceptance:** privileged actions and policy decisions can be reconstructed from bounded, integrity-checked audit records.

### T22.7 — Abuse, fairness and compliance verification

- [ ] Test noisy-neighbor workloads, quota races, retry storms, cache isolation and revocation.
- [ ] Add race, fuzz, fault-injection and multi-tenant integration tests.
- [ ] Verify that accounting and telemetry do not expose prompts, document content or credentials.
- [ ] Publish a tenant-isolation and resource-governance matrix.

**Acceptance:** tenant security, quota enforcement and audit guarantees are supported by repeatable adversarial tests.

## 4. Dependencies and downstream mapping

The gateway and agent workflow provide request and tool boundaries; the registry provides artifact ownership; the scheduler and memory manager enforce resource budgets. Fleet orchestration consumes tenant-aware worker identity and policy decisions but may not bypass them.

## 5. Definition of Done

- [ ] Identity and authorization contracts are consistent across local and remote operations.
- [ ] Hard quotas cover request, memory, cache, storage and tool resource dimensions.
- [ ] Usage events are idempotent and clearly label measurements versus estimates.
- [ ] Tenant isolation covers retrieval, sessions, queues, memory and caches.
- [ ] Credential revocation and audit guarantees pass negative security tests.
- [ ] Public documentation states the exact guarantees and remaining limitations.

**Guardrail:** a tenant ID in a request body is not authentication. Tenant boundaries must be derived from a trusted principal and enforced again at the resource owner.
