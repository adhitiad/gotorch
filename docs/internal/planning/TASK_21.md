# TASK 21 — Runtime Observability & Operational Reliability

> **Status:** Complete — T21.0–T21.7 complete
> **Target branch:** main
> **Target implementation phase:** P25
> **Dependencies:** TASK_12 reproducible benchmark methodology; TASK_13 production hardening; TASK_14 runtime lifecycle; TASK_15 memory residency; TASK_16 workflow/RAG; TASK_17 gateway; TASK_18 integration qualification.

## 1. Objective

Make runtime behavior inspectable across model loading, inference, memory, workflows, retrieval and distributed serving without exposing prompts, document contents, credentials or other sensitive payloads. Observability must be useful in a local process and in a multi-node deployment.

## 2. Design constraints

- Define stable event and metric semantics before adding exporter-specific integrations.
- Keep local operation possible with no telemetry collector or hosted service.
- Bound metric cardinality, trace buffers, log queues and profile collection.
- Redact by default; raw prompt, completion, document and tool payloads are not telemetry labels.
- Protect diagnostic endpoints and make expensive profiling opt-in.
- Report logical, virtual/mapped and resident memory as distinct measurements.

## 3. Work breakdown

### T21.0 — Telemetry taxonomy and correlation model

- [x] Define request, session, model revision, workflow run, worker and tenant correlation identifiers.
- [x] Define lifecycle events and stable error categories across runtime packages.
- [x] Specify trace propagation and local/no-export behavior.

**Acceptance:** one request can be followed across runtime stages and workers without relying on prompt text or other sensitive payloads.

### T21.1 — Metrics contract and bounded collection

- [x] Define typed counters, gauges and histograms for load, queue, prefill, decode, cache, memory, RAG, tools and gateway behavior.
- [x] Use bounded labels and reject uncontrolled user-supplied label values.
- [x] Provide a local in-process metrics implementation and optional exporter adapters.

**Acceptance:** core runtime remains functional without an exporter; metric cardinality and memory consumption are bounded.

### T21.2 — Distributed tracing

- [x] Instrument model resolution/load, tokenization, prefill/decode, retrieval, tool execution, gateway routing and worker RPC.
- [x] Propagate trace context across process and host boundaries.
- [x] Record deadlines, cancellation and stage timings without capturing protected content.

**Acceptance:** a distributed request has linked spans with stable correlation IDs and no mandatory external tracing service.

### T21.3 — Structured logs and redaction

- [x] Define structured event fields, severity and error context conventions.
- [x] Redact secrets, credentials, prompts, completions, document contents and tool payloads by default.
- [x] Add configurable retention and bounded asynchronous delivery with synchronous-safe fallback.
- [x] Prevent log failures from blocking or crashing inference.

**Acceptance:** adversarial fixtures containing sensitive values prove that defaults do not leak them into logs.

### T21.4 — Health, readiness and diagnostic snapshots

- [x] Define liveness, readiness, degraded and draining states separately.
- [x] Expose authenticated health/diagnostic APIs with minimal information for unauthenticated callers.
- [x] Add bounded snapshots for sessions, goroutines, queues, file descriptors, mappings, cache and workers.
- [x] Make expensive profiles opt-in and access controlled.

**Acceptance:** operators can distinguish process health from model/worker readiness without exposing internal secrets or unbounded diagnostic output.

### T21.5 — Memory and inference profiling

- [x] Correlate heap, mapped virtual bytes, resident set, KV-cache use and workspace allocations.
- [x] Track load time, TTFT, inter-token latency, queue wait, batch size and worker utilization.
- [x] Provide sampled and bounded profiling with explicit overhead disclosure.

**Acceptance:** reports distinguish measured values from estimates and do not mislabel mapped bytes as physical resident memory.

### T21.6 — SLOs, alert rules and exporter adapters

- [x] Define reference SLI/SLO examples for latency, error rate, queue saturation, worker availability and memory pressure.
- [x] Provide vendor-neutral export contracts and at least one documented integration path without making it mandatory.
- [x] Document actionable alert thresholds as deployment-specific configuration, not universal guarantees.

**Acceptance:** a local deployment can inspect health and metrics, while a remote deployment can export telemetry through optional adapters.

### T21.7 — Overhead, security and platform verification

- [x] Measure instrumentation overhead on representative local and multi-node workloads.
- [x] Test queue saturation, exporter failure, trace sampling, redaction, access control and shutdown cleanup.
- [x] Verify Windows AMD64, Linux AMD64 and Linux ARM64.
- [x] Publish operational diagnostics and data-retention guidance.

**Acceptance:** telemetry remains bounded under load and exporter failure does not corrupt model execution or leak sensitive data.

## 4. Dependencies and downstream mapping

This workstream instruments the runtime and orchestration components; it does not own their correctness. TASK_12 supplies benchmark methodology, TASK_13 owns general production/security governance, and TASK_22 consumes telemetry for tenant-level metering and policy.

## 5. Definition of Done

- [x] Runtime and gateway expose stable, bounded metrics and correlation identifiers.
- [x] Traces cover the supported local and distributed request path.
- [x] Logs and diagnostics redact protected data by default.
- [x] Health/readiness semantics and operational snapshots are documented.
- [x] Instrumentation overhead and failure behavior are tested.
- [x] Optional exporters do not become mandatory runtime dependencies.

**Guardrail:** observability is not permission to capture user content. Diagnostic usefulness must not override privacy, tenant isolation or resource bounds.
