# TASK 47 — Runtime Observability & Monitoring MCP Integration

> **Status:** Proposed — integration planning only; no new telemetry pipeline or monitoring endpoint is implied.
> **Priority:** P1.
> **Target branch:** main.
> **Dependencies:** TASK_21 (runtime observability contracts; T21.0–T21.7 recorded complete), TASK_45 (modern MCP protocol), TASK_46 (runtime tool policy and principal propagation), TASK_13 (security controls).
> **Related:** docs/internal/planning/TASK_21.md, TASK_45, TASK_46 and docs/internal/audit/.

## 1. Problem statement

GoTorch already has a dedicated Runtime Observability & Operational Reliability workstream: TASK_21. It defines bounded metrics, distributed traces, structured logs/redaction, health/readiness, diagnostic snapshots, profiling, SLO examples, exporter contracts and overhead/security/platform verification. TASK_21 is recorded complete for its declared scope.

Therefore TASK_47 must not rebuild metrics, tracing, logging, health checks, exporters, dashboards or an alerting framework. The remaining proposed integration is to expose a carefully selected, read-only subset of those existing signals to authorized MCP clients through the modern MCP surface from TASK_45.

The runtime inspection and inference surface is owned by TASK_46. TASK_47 owns only observability/monitoring query tools and the mapping to existing TASK_21 contracts.

## 2. Objective

Let an authorized agent/operator inspect runtime health, bounded metric summaries and approved inference-run metadata through MCP, while preserving TASK_21's redaction, cardinality, retention, sampling and access-control rules.

This is an integration adapter, not a second source of telemetry truth.

## 3. Guardrails

1. Reuse TASK_21 contracts and implementations. T47.0 must identify actual source APIs before tool schemas are finalized.
2. Read-only surface only. No reset counters, change SLOs, change exporters, enable profiles, restart services, alter queues or mutate runtime policy.
3. No prompt/completion/document/tool payloads, secrets, credentials, raw file paths or arbitrary environment variables in tool output.
4. Never accept caller-controlled metric label names/values, raw query expressions, arbitrary log filters or high-cardinality dimensions.
5. Enforce verified MCP caller principal and TASK_46 per-tool authorization; default deny.
6. Bound time range, result count, response bytes, pagination, concurrency and query cost.
7. Keep current health state distinct from historical metric windows and distinguish measured values from estimates.
8. Do not expose distributed worker/tenant details to callers outside their authorized scope.
9. Do not add a new metrics library, tracing SDK, log stack, exporter, dashboard service or monitoring database by default.
10. No version/release metadata changes.

## 4. Proposed read-only MCP query surface

Final names and fields are selected only after T47.0 maps existing TASK_21 APIs.

| Proposed tool | Purpose | Restrictions |
| --- | --- | --- |
| get_runtime_health | Read liveness/readiness/degraded/draining state | Minimal status, no secret configuration or host details |
| get_runtime_metrics | Read a bounded summary of predeclared metrics | Fixed metric allowlist; bounded window; no arbitrary labels/PromQL |
| get_inference_run_summary | Read approved run timing/backend/token/resource metadata | Opaque run ID; caller-scoped; no prompt/completion content |
| list_runtime_events | Read recent sanitized operational events | Fixed event categories; bounded pagination; redaction before storage and before response |
| get_slo_summary | Read configured SLI/SLO status and window | Only declared SLOs; thresholds disclosed as deployment configuration, not universal guarantee |

Do not expose all raw traces or logs. A future trace-inspection surface requires a separate privacy/security review and may remain out of scope.

## 5. Work breakdown

### T47.0 — TASK_21 implementation and API audit

- [ ] Read TASK_21 and trace source/test implementations for health/readiness, metrics snapshots, trace summaries, event logs, inference timing, SLO status and redaction.
- [ ] Map each proposed MCP tool to an existing API and its authorization boundary.
- [ ] Distinguish data that exists now from metrics that are planned, estimated, unavailable or only locally observable.
- [ ] Verify caller identity propagation from TASK_45/TASK_46 and existing TASK_21 access-control model.
- [ ] Define a fixed allowlist of fields/metrics and explicit non-exposure list.
- [ ] Reject or defer any proposed tool that requires a new telemetry subsystem.

**Acceptance:** docs/internal/audit/TASK_47_AUDIT_T47.0.md contains a source-backed tool-to-API map, data classification and no-go decisions.

### T47.1 — Read-only health and metrics tools

- [ ] Implement health/readiness queries using existing TASK_21 contract.
- [ ] Implement metric summaries only for metrics already collected and supported by bounded snapshots.
- [ ] Restrict metric names to a compile-time or operator-controlled allowlist; never accept raw query syntax or arbitrary label selectors.
- [ ] Return metric type, unit, time window, aggregation and availability status so counters/gauges/histograms are not conflated.
- [ ] Use explicit unavailable/unsupported results rather than returning zero for missing instrumentation.

**Acceptance:** outputs are deterministic, bounded, typed and correctly distinguish zero from unavailable.

### T47.2 — Run summaries and sanitized operational events

- [ ] Integrate inference run summaries from TASK_46 and TASK_21 correlation identifiers.
- [ ] Scope run IDs and event visibility to authenticated caller permissions.
- [ ] Expose only approved metadata such as status, timestamps, stage durations, backend identity, token counts and bounded resource measurements.
- [ ] Redact or exclude prompt text, generated content, document content, tool payloads, secrets and filesystem paths.
- [ ] Bound event pagination, retention and response bytes; prevent event streams from becoming unbounded MCP responses.

**Acceptance:** cross-caller access is denied and adversarial sensitive fixtures do not appear in tool responses.

### T47.3 — SLO summary and failure semantics

- [ ] Expose only SLOs already configured and declared by TASK_21/deployment config.
- [ ] Return observation window, sample sufficiency, measurement source and status.
- [ ] Distinguish missing data, insufficient samples, degraded and healthy states; never infer healthy from absent measurements.
- [ ] Do not create new universal latency or availability thresholds.

**Acceptance:** SLO summaries can be independently reconciled with existing runtime telemetry source and are honest about sample/data gaps.

### T47.4 — Security, cost and privacy verification

- [ ] Test authn/authz, caller scoping, bounded ranges, pagination, output caps, concurrency and cancellation.
- [ ] Test redaction using seeded prompt, completion, document, token, path and credential canaries.
- [ ] Verify arbitrary metric names, labels, expressions, log contents and trace IDs cannot bypass the allowlist.
- [ ] Measure additional query overhead; do not let MCP monitoring compete materially with inference.
- [ ] Verify exporter failure or missing instrumentation does not break runtime or misreport values.

**Acceptance:** no sensitive canary is disclosed; monitoring calls remain bounded and fail safely.

### T47.5 — Documentation and verification

- [ ] Document exact tools, roles, metric availability, units, windows, retention and privacy boundaries.
- [ ] Update TASK_45/TASK_46 client configuration docs and TASK_21 integration references.
- [ ] Add docs/internal/audit/TASK_47_AUDIT_T47.0.md and a final conformance/privacy record.
- [ ] Run docs validation, unit/integration/race/security tests and relevant native platform CI.

**Acceptance:** deployed MCP monitoring behavior agrees with TASK_21 operational docs and declared authorization matrix.

## 6. Code and package boundary

Reuse cmd/gotorch-mcp for protocol/tool routing, TASK_21 observability source APIs and TASK_46 principal/policy propagation. Candidate file cmd/gotorch-mcp/observability_tools.go is conditional. No new core observability package or exporter is authorized.

If T47.0 discovers a missing metric/event in underlying runtime, route that gap to TASK_21's owning docs and current implementation rather than implementing an uncoordinated parallel telemetry system. Update TASK_21 only if the original observability contract itself requires a genuine extension.

## 7. Non-goals

- Reimplementing TASK_21 telemetry, metrics, traces, logs, health checks or exporters.
- Raw trace/log browsing or prompt/completion capture.
- Metric resets, policy changes, exporter management, profiling activation or runtime mutation.
- External dashboard/monitoring service or mandatory third-party SDK.
- Runtime model inspection/inference actions; TASK_46 owns those.
- MCP protocol/transport implementation; TASK_45 owns that.

## 8. Definition of Done

- [ ] T47.0 maps every tool to an existing TASK_21 source API and approved data class.
- [ ] Only fixed, bounded, read-only queries are available.
- [ ] Metrics include type/unit/window/availability and do not conflate missing with zero.
- [ ] Health, run summaries, events and SLOs use caller scoping and redaction.
- [ ] Prompt/completion/document/tool contents and secrets are not exposed.
- [ ] Query cost, result size, range and concurrency are bounded.
- [ ] Monitoring output reconciles with underlying TASK_21 data and has measured overhead.
- [ ] Security, privacy, race, docs and relevant native CI checks pass.
- [ ] Maintainer review approves each exposed signal/tool.

**Planning status only:** TASK_47 is an MCP integration proposal. It does not mean observability instrumentation is missing or that a monitoring dashboard/service exists.
