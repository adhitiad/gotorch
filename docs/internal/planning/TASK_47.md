# TASK 47 — Runtime Observability & Monitoring MCP Integration

> **Status:** T47.0 audit and T47.1 health/metrics tools complete (2026-12-14, `docs/internal/audit/TASK_47_AUDIT_T47.0.md`); T47.2–T47.5 not implemented. No new telemetry pipeline or monitoring endpoint is implied by the audit.
> **Priority:** P1.
> **Target branch:** main.
> **Dependencies:** TASK_21 (runtime observability contracts; T21.0–T21.7 recorded complete), TASK_45 (modern MCP protocol), TASK_46 (runtime tool policy and principal propagation), TASK_13 (security controls).
> **Related:** docs/internal/planning/TASK_21.md, TASK_45, TASK_46 and docs/internal/audit/.
>
> **Handoff from TASK_46 (2026-12-14):** TASK_46 T46.0–T46.6 are implemented. TASK_47 should reuse, not duplicate: verified caller-principal propagation (`cmd/gotorch-mcp/runtime_auth.go`, `RuntimeCaller` in context; principal bearer tokens are a startup env snapshot and rotation requires controlled restart), per-tool authorization (`RuntimePolicy.ToolAllowed`, default deny), and TASK_21 audit emission (`cmd/gotorch-mcp/runtime_audit.go`: one redacted `observability.LogRecord` per runtime call, stage `tool.execute`, fields `tool/principal/decision/reason/alias`, correlation `ModelID/ModelRevision`, `DurationMS`, `tokens_generated`). TASK_46 inference is synchronous with no run registry, so any future `get_inference_run_summary` run-ID surface needs its own caller-scoped run design in T47.0 rather than assuming TASK_46 stored runs. See `docs/internal/planning/TASK_46.md` T46.6 evidence and `docs/internal/audit/TASK_46_SECURITY_T46.4.md`.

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

- [x] Read TASK_21 and trace source/test implementations for health/readiness, metrics snapshots, trace summaries, event logs, inference timing, SLO status and redaction.
- [x] Map each proposed MCP tool to an existing API and its authorization boundary.
- [x] Distinguish data that exists now from metrics that are planned, estimated, unavailable or only locally observable.
- [x] Verify caller identity propagation from TASK_45/TASK_46 and existing TASK_21 access-control model.
- [x] Define a fixed allowlist of fields/metrics and explicit non-exposure list.
- [x] Reject or defer any proposed tool that requires a new telemetry subsystem.

**Acceptance:** docs/internal/audit/TASK_47_AUDIT_T47.0.md contains a source-backed tool-to-API map, data classification and no-go decisions.

**Bukti T47.0 (2026-12-14):**

- Dokumen audit: `docs/internal/audit/TASK_47_AUDIT_T47.0.md` memetakan kelima alat yang diusulkan ke existing API (`src/observability`, `src/gateway` sebagai preceden, `src/inference/model_runtime.go`, `cmd/gotorch-mcp`) dengan klasifikasi measured/kumulatif/estimasi/unavailable/konfigurasi dan keputusan no-go.
- Keputusan per alat: `get_runtime_health` didukung langsung dari `CollectHealth` (T47.1); `get_runtime_metrics`, `get_inference_run_summary`, `list_runtime_events`, dan `get_slo_summary` bersyarat pada wiring yang dinyatakan eksplisit (registry+pencatatan pada call site existing dengan allowlist tiga metrik; desain run store sempit caller-scoped pada audit §5 yang me-reuse `RetentionConfig`; retensi ring record audit yang sudah teredaksi dengan scope principal; konfigurasi SLO operator tanpa mengekspos `ReferenceSLOs` sebagai SLO deployment).
- Fakta penentu yang dicatat audit: proses MCP hari ini tidak mengikat `observability.Registry`/`MemoryRecorder`/`CollectHealth`/`EvaluateSLO` sama sekali (hanya audit `LogRecord` ke stderr), span inferensi tidak tercatat (generator adapter tanpa `Tracer`), metrik di luar allowlist tidak memiliki call site yang jujur, dan `Snapshot` tidak membawa timestamp sehingga jendela metrik adalah kumulatif sejak start.
- Verifikasi: `go test ./cmd/gotorch-mcp ./src/observability ./src/gateway ./src/inference -count=1` → PASS keempat paket (Windows AMD64 lokal); pencarian literal kelima nama alat hanya menemukan baris usulan TASK_47 §4; tidak ada perubahan kode pada item ini.

### T47.1 — Read-only health and metrics tools

- [x] Implement health/readiness queries using existing TASK_21 contract.
- [x] Implement metric summaries only for metrics already collected and supported by bounded snapshots.
- [x] Restrict metric names to a compile-time or operator-controlled allowlist; never accept raw query syntax or arbitrary label selectors.
- [x] Return metric type, unit, time window, aggregation and availability status so counters/gauges/histograms are not conflated.
- [x] Use explicit unavailable/unsupported results rather than returning zero for missing instrumentation.

**Acceptance:** outputs are deterministic, bounded, typed and correctly distinguish zero from unavailable.

**Bukti T47.1 (2026-12-14):**

- `cmd/gotorch-mcp/observability_tools.go` — `get_runtime_health` dibangun dari `observability.CollectHealth` (Ready dari `BoundedInferenceModels.ReadyCount`, satu antrean terukur `inference` dari `QueueDepth` agregat baru, FD ter-cache 5 detik mengikuti preceden gateway) dan diproyeksikan allowlist saja (workers/sessions/cache yang tidak dimiliki proses MCP tidak diekspos); `get_runtime_metrics` tanpa argumen membaca registry proses dengan allowlist compile-time tiga metrik (`gotorch_generation_tokens_total`, `gotorch_tool_calls_total`, `gotorch_tool_duration_seconds`), envelope `collected_at` + `basis: cumulative_since_process_start`, per metrik kind/unit/deskripsi/agregasi/`available` eksplisit, series terproyeksi per kind. Kegagalan koleksi health menghasilkan `runtime observability unavailable` generik.
- Pencatatan metrik pada call site existing: `recordRuntimeToolMetrics` dari `auditedRuntimeCall` (`runtime_audit.go`) mencatat `gotorch_tool_calls_total` + `gotorch_tool_duration_seconds` dengan outcome dari klasifikasi audit existing (success/error/cancelled/denied) dan `gotorch_generation_tokens_total{kind=decode}` hanya pada sukses inferensi dengan token > 0 (prefill tidak pernah diestimasi); pencatatan best-effort tidak mengubah hasil panggilan. Registry diikat di `NewServerWithRuntimePolicy`/`NewServerWithRuntimeModels` (`newRuntimeMetricsRegistry`, `RegisterDefaults`); registry nil berarti pencatatan no-op dan metrik melaporkan unavailable, dan alat metrik hanya diiklankan bila registry terikat. Panggilan `get_runtime_metrics` sendiri tercatat **sesudah** snapshot responsnya diambil (dinyatakan pada deskripsi alat).
- Otorisasi & iklan: kedua nama ditambahkan ke `knownTools` (`runtime_policy_validate.go`, default deny tetap berlaku), dispatch melalui `auditedRuntimeCall` existing, definisi hanya pada jalur modern `toolDefinitions()` bila policy enabled; jalur legacy tetap lima alat dokumentasi.
- Perbaikan wiring: di `main.go`, instance server hasil `NewServerWithRuntimeModels` kini dipasangi ulang principal teresolusi dan audit logger yang sama — sebelumnya deployment dengan model termuat kehilangan keduanya karena instance dibuat ulang setelah pemasangan.
- Uji: `observability_tools_test.go` (health ready/not_ready + proyeksi tanpa dimensi asing, penolakan viewer/tak terautentikasi generik, argumen tak dikenal ditolak, iklan modern-only + tidak terikat registry tidak diiklankan, unavailable sebelum pencatatan, pencatatan outcome success/denied + histogram konsisten bounds/counts, nol terukur vs unavailable, token generasi decode, konkurensi 16 panggilan, validasi policy default-deny); dua assertion hitungan alat existing diperbarui (+2 alat observabilitas).
- Verifikasi: `go build`, `go vet`, `go test ./cmd/gotorch-mcp/... ./src/observability/... -count=1` → PASS; `CC=gcc go test -race ./cmd/gotorch-mcp/... -count=1` → PASS (Windows AMD64 lokal); cross-build `CGO_ENABLED=0` windows/amd64, linux/amd64, linux/arm64 untuk `cmd/gotorch-mcp` → lulus. Native Linux/ARM64 tetap milik CI saat push.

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
