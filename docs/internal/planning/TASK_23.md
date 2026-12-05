# TASK 23 — Worker Fleet Lifecycle & Deployment Orchestration

> **Status:** Planned
> **Target branch:** main
> **Target implementation phase:** P27
> **Dependencies:** TASK_10 CLI/developer tooling; TASK_13 production governance; TASK_17 gateway and worker protocol; TASK_19 artifact registry; TASK_21 observability; TASK_22 tenant policy; existing TASK_7/TASK_10 distributed identity and worker contracts.

## 1. Objective

Provide a Go-native control plane for registering, configuring, upgrading, draining, recovering and retiring GoTorch runtime workers across local processes and separate hosts. The control plane coordinates desired state through authenticated APIs; it does not become a general-purpose remote shell or a mandatory cluster platform.

## 2. Scope and non-goals

- Support a single-host deployment first, then prove multi-host behavior using separate machines.
- Use explicit desired/observed state and bounded reconciliation; do not infer health from registration alone.
- Keep worker execution and model serving available without a remote controller for supported local use cases.
- Do not require Kubernetes, Docker, a cloud provider or an external inference runtime.
- Optional deployment adapters may integrate with external schedulers, but core worker lifecycle semantics remain Go-native.
- Remote management must use authenticated, versioned RPC/API operations; arbitrary shell execution is out of scope.

## 3. Work breakdown

### T23.0 — Fleet topology and desired-state model

- [ ] Audit current worker identity, registration, heartbeat, distributed transport and gateway state.
- [ ] Define cluster, worker group, worker instance, desired version, observed version and lifecycle state.
- [ ] Specify reconciliation ownership, idempotency, deadlines and bounded retry policy.

**Acceptance:** desired and observed state are distinct, versioned and testable without a multi-host deployment.

### T23.1 — Worker bootstrap and secure enrollment

- [ ] Define a minimal worker bootstrap configuration and enrollment flow.
- [ ] Bind worker identity to authenticated credentials/certificates and an explicit trust domain.
- [ ] Support credential rotation, expiration and revocation through TASK_22 contracts.
- [ ] Reject duplicate, stale or unauthorized enrollment attempts.

**Acceptance:** only an authenticated worker can join a permitted group, and enrollment is auditable.

### T23.2 — Capability, readiness and placement reconciliation

- [ ] Reconcile reported model/runtime capabilities against immutable registry manifests.
- [ ] Separate process liveness, worker readiness, model readiness and draining state.
- [ ] Place requests only on workers compatible with runtime, model revision, dtype, quantization and policy.
- [ ] Quarantine workers with corrupt state or incompatible capability advertisements.

**Acceptance:** stale or incompatible workers are removed from eligible routing before they receive new work.

### T23.3 — Versioned deployment and configuration

- [ ] Define signed/versioned deployment manifests for worker binary, runtime config and model revisions.
- [ ] Validate platform, API compatibility and required resources before rollout.
- [ ] Apply configuration transactionally with a recorded previous-known-good revision.
- [ ] Keep secrets outside manifests and use scoped credential providers.

**Acceptance:** every worker reports the exact binary/config/model revision it is running; partial updates do not become ready.

### T23.4 — Rolling rollout, drain and shutdown

- [ ] Implement bounded rolling update with max-unavailable/max-surge style controls.
- [ ] Stop new admissions before draining active sessions and streaming requests.
- [ ] Define deadlines and explicit handling for requests that cannot finish before drain timeout.
- [ ] Release mapped model and KV-cache references only after session cleanup.

**Acceptance:** rolling updates do not silently terminate accepted work or leak model/memory resources.

### T23.5 — Failure detection, recovery and quarantine

- [ ] Distinguish worker crash, slow worker, network partition and unhealthy model state.
- [ ] Define retry budgets, re-registration and recovery checkpoints where safe.
- [ ] Quarantine repeatedly failing workers and require explicit or policy-driven requalification.
- [ ] Prevent duplicate side effects during worker retry and workflow resume.

**Acceptance:** failure injection produces bounded recovery and does not claim exactly-once network delivery.

### T23.6 — Control-plane API and operator tooling

- [ ] Provide authenticated APIs/CLI for inspect, enroll, configure, deploy, drain, rollback and retire.
- [ ] Add audit events, readiness views, rollout status and safe diagnostics.
- [ ] Keep control-plane access separate from data-plane inference requests.
- [ ] Document local standalone operation and external scheduler adapter boundaries.

**Acceptance:** operators can manage workers without direct shell access to remote hosts or a mandatory hosted platform.

### T23.7 — Multi-host, security and recovery qualification

- [ ] Test separate-host enroll, rollout, drain, rollback, partition, restart and recovery.
- [ ] Verify Windows AMD64, Linux AMD64 and Linux ARM64 worker compatibility where supported.
- [ ] Test mTLS/credential revocation, stale messages, replay, queue saturation and controller restart.
- [ ] Publish supported topology, failure and recovery matrices.

**Acceptance:** multi-host support is claimed only after separate-machine tests pass with reproducible evidence.

## 4. Dependencies and downstream mapping

This workstream builds on the serving gateway rather than replacing it. The registry supplies immutable artifacts, observability exposes lifecycle state, tenant governance supplies identity and budgets, and the controller reconciles worker state through authenticated bounded messages.

## 5. Definition of Done

- [ ] Worker lifecycle and desired-state contracts are versioned and documented.
- [ ] Secure enrollment, readiness, capability reconciliation and quarantine work end to end.
- [ ] Deployments are versioned, transactional, drain-aware and rollback-capable.
- [ ] Failures and controller restarts have bounded, tested recovery semantics.
- [ ] Separate-host qualification evidence exists before multi-host support is advertised.
- [ ] Local serving remains usable without a mandatory controller or external orchestrator.

**Guardrail:** orchestration is not permission to execute arbitrary commands on worker hosts. Control-plane operations must be typed, authenticated, auditable and narrowly scoped.
