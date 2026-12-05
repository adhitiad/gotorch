# TASK 17 — Distributed Inference Gateway & Serving Control Plane

> **Status:** Planned  
> **Target branch:** main  
> **Target implementation phase:** P21  
> **Dependencies:** TASK_9 serving lifecycle; TASK_10 CLI/registry; TASK_13 security/operations; TASK_14 model runtime; TASK_15 memory/residency; TASK_16 workflow/RAG; existing distributed identity, transport and worker contracts.

## 1. Objective

Build a Go-native serving gateway that exposes local and distributed model inference through bounded APIs. The gateway routes requests to compatible model workers, manages queues and streaming responses, and reports worker/model health without coupling network transport to tensor or kernel packages.

## 2. Scope and non-goals

The initial distributed execution model is request routing across model replicas/workers. Model-parallel execution, automatic parameter sharding, elastic cluster membership and cross-region scheduling are separate capabilities and must not be implied by a working HTTP gateway.

The local fast path must remain available without a network hop. The reusable inference library must not require the gateway server.

## 3. Design constraints

- Use Go-native HTTP and transport interfaces for the first gateway implementation. A standard-library HTTP server is the baseline; gRPC or protocol-specific adapters are optional follow-on work.
- Publish only an explicitly versioned API subset. OpenAI-compatible endpoint names do not imply full OpenAI API compatibility.
- Bound request body, prompt tokens, generated tokens, active requests, queue depth, batch size, stream duration and response bytes.
- Honor request cancellation and deadlines through queueing, routing, worker execution and streaming.
- Authenticate clients and workers separately. Protect remote worker control and inference traffic with TLS/mTLS according to the existing security policy.
- Never log API keys, prompts, retrieved documents, generated output or raw tensor payloads by default.
- Remote retries require an idempotency policy and must not silently duplicate generation or side-effecting workflow steps.
- Capability discovery must be verified against executable operators, model manifests and available memory; a metadata declaration alone cannot route production work.

## 4. Work breakdown

### T17.0 — Gateway topology and API contract

- [ ] Audit existing inference sessions, CLI, model registry, distributed worker identity, TCP/mTLS transport, resource limits and observability contracts.
- [ ] Define control plane versus data plane responsibilities.
- [ ] Define local-only, single-host multi-process and multi-host deployment topologies.
- [ ] Define API versioning, request/response schemas, error mapping and compatibility statement.
- [ ] Specify model/worker capability advertisements and the evidence required before routing.

**Acceptance:** a topology and API contract distinguishes local serving, multi-process routing and verified multi-host serving.

### T17.1 — HTTP inference API

- [ ] Implement versioned /v1/models, /v1/chat/completions and /v1/embeddings subsets only where the underlying model task is supported.
- [ ] Add health, readiness and bounded diagnostics endpoints.
- [ ] Implement JSON request validation, request IDs, structured errors and maximum body/token limits.
- [ ] Implement Server-Sent Events (SSE) streaming with cancellation, terminal event semantics and disconnect cleanup.
- [ ] Keep chat, text completion and embedding capabilities distinct in model metadata and routing.

**Acceptance:** documented endpoints pass schema, malformed-request, cancellation and streaming integration tests.

### T17.2 — Worker registration and model capability directory

- [ ] Define worker registration, heartbeat, lease/expiry, identity and versioned capability descriptors.
- [ ] Advertise model revision, architecture, tokenizer, quantization, operator set, context limits, platform, memory budget and concurrency.
- [ ] Reject stale, unverifiable or incompatible worker capabilities.
- [ ] Define model load/unload state and readiness gates separate from process liveness.
- [ ] Integrate existing distributed identity and authentication without leaking network types into model packages.

**Acceptance:** only healthy workers with a matching executable model capability are eligible for a request.

### T17.3 — Scheduling, batching and backpressure

- [ ] Implement local-first routing and explicit remote-worker routing policies.
- [ ] Route by model identity/revision, task, context, quantization compatibility, memory reservation and worker load.
- [ ] Add bounded FIFO/fair queues, admission control, deadlines and overload responses.
- [ ] Add compatible dynamic batching and prefill/decode scheduling only after correctness tests.
- [ ] Add worker draining, graceful shutdown and in-flight request completion/cancellation.
- [ ] Define retry, failover and duplicate-request handling for each API operation.

**Acceptance:** overload and worker failure remain bounded and observable; no request is routed to an incompatible model.

### T17.4 — Streaming and session coordination

- [ ] Stream tokens/results from worker to gateway with bounded buffers and backpressure.
- [ ] Propagate cancellation, deadline and client disconnect to the active worker.
- [ ] Define affinity for KV-cache/session state and behavior when a worker becomes unavailable.
- [ ] Prevent a retry from silently restarting a generation unless the API explicitly permits restart semantics.
- [ ] Add concurrent stream, slow-client, disconnect and worker-loss tests.

**Acceptance:** stream termination releases all request, worker and KV-cache resources.

### T17.5 — Authentication, isolation and security

- [ ] Define client authentication, key rotation, scopes and per-tenant quotas.
- [ ] Authenticate worker identities and authorize worker registration, health and control-plane actions.
- [ ] Enforce TLS/mTLS for remote worker communication and secure defaults for network listeners.
- [ ] Add rate limits, request budgets, abuse controls and bounded error messages.
- [ ] Isolate tenant model access, retrieval metadata and workflow state.
- [ ] Add audit events without collecting raw prompts, documents, tokens or secrets.
- [ ] Threat-model SSRF, prompt injection, malicious model metadata, oversized streams and unauthenticated worker injection.

**Acceptance:** unauthorized clients/workers cannot access model or control-plane capabilities, and security tests cover the declared threat model.

### T17.6 — Operations and multi-node verification

- [ ] Expose request latency, queue wait, TTFT, tokens/sec, batch size, active streams, worker health, memory budgets and routing decisions.
- [ ] Provide graceful startup/shutdown, worker drain, configuration validation and operational runbooks.
- [ ] Add multi-process tests using real OS processes and the existing transport abstractions.
- [ ] Add opt-in multi-machine tests with explicit host configuration, mTLS and reproducible model fixtures.
- [ ] Test node loss, network partition, slow worker, corrupt response, queue saturation and gateway restart.
- [ ] Publish the topology actually tested; a loopback test is not multi-node evidence.

**Acceptance:** multi-host capability is claimed only after the multi-machine harness passes on separate hosts and operational failure behavior is documented.

## 5. Dependencies and downstream mapping

P21 maps to TASK_17. It consumes model/session APIs from TASK_14, memory admission from TASK_15, orchestration/RAG APIs from TASK_16 and worker/transport foundations from P10. TASK_17 provides the serving plane; it does not replace distributed training or the existing collective engine.

## 6. Definition of Done

- [ ] A documented Go-native HTTP gateway serves explicitly supported model tasks.
- [ ] Local serving works without remote workers or hosted control-plane services.
- [ ] Request routing, queues, streaming, cancellation and resource budgets are bounded.
- [ ] Authentication and transport security are verified for clients and remote workers.
- [ ] Multi-process and multi-machine evidence are reported separately.
- [ ] Operational metrics and failure runbooks reflect actual implementation.

**Guardrail:** a gateway that forwards requests to one local process is not a distributed inference system. Multi-node claims require separate-host evidence.
