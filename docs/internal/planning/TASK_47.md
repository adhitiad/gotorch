# TASK 47 — Runtime Observability & Monitoring MCP Integration

> **Status:** Implemented T47.0–T47.5 (2026-12-14): audit, health/metrics tools, run-summary/events tools, SLO summary, security/cost/privacy verification, and documentation are in `cmd/gotorch-mcp` and the public usage/security/observability guides. Definition of Done remains pending maintainer review and native CI evidence on push (see §8); no new telemetry pipeline or monitoring endpoint was added.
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

- [x] Integrate inference run summaries from TASK_46 and TASK_21 correlation identifiers.
- [x] Scope run IDs and event visibility to authenticated caller permissions.
- [x] Expose only approved metadata such as status, timestamps, stage durations, backend identity, token counts and bounded resource measurements.
- [x] Redact or exclude prompt text, generated content, document content, tool payloads, secrets and filesystem paths.
- [x] Bound event pagination, retention and response bytes; prevent event streams from becoming unbounded MCP responses.

**Acceptance:** cross-caller access is denied and adversarial sensitive fixtures do not appear in tool responses.

**Bukti T47.2 (2026-12-14):**

- Store run sempit caller-scoped sesuai desain audit T47.0 §5: `cmd/gotorch-mcp/observability_runs.go` (`runtimeRunStore` dengan kapasitas dan TTL lazy-sweep dari `RetentionConfig` yang di-clamp keras ke [1, 1024], eviksi drop-oldest, lookup `principal` cocok, ID dari `observability.NewCorrelationID()`). Record dibuat di `callRunBoundedInference` hanya setelah admission lolos (sukses/gagal/timeout/cancelled/panic sama-sama tercatat) memakai `inferenceRunFinish` + `observability.Classify`; tidak ada prompt, output, teks error mentah, atau handle tensor/model di store. Respons sinkron kini membawa field aditif `run_id` untuk lookup oleh pemiliknya; kegagalan tetap memakai teks error generik existing tanpa ID.
- `get_inference_run_summary`: format ID divalidasi ketat (32 hex kecil non-nol) dan semua kegagalan — format salah, tak dikenal, kedaluwarsa, milik principal lain, role salah, tak terautentikasi — mengembalikan denial generik identik `request denied` (tanpa oracle); argumen di luar `run_id` (termasuk `trace_id`) ditolak skema ketat. Proyeksi hanya alias/model/revision, backend aktual, waktu mulai/selesai, durasi, token (dihilangkan bila tak tersedia), token maks, finish reason, dan kategori error bila gagal.
- `list_runtime_events` (`cmd/gotorch-mcp/observability_events.go`): ring retensi adapter berbatas (`boundedAuditRing`, salinan dalam record + Fields saat Emit dan snapshot, drop-oldest) menerima record yang sudah diredaksi `Logger` lewat tee sink produksi `newAuditTeeLogger` (JSONSink stderr existing tetap menerima salinan); `main.go` mengikat logger tee ke ring instance server aktif termasuk sesudah pembuatan ulang instance dengan model. Handler memfilter hanya record ber-`principal` sama dengan pemanggil terverifikasi, memproyeksikan allowlist `{tool, decision, reason, alias, tokens_generated}` plus time/level/message/stage/phase/error_category/duration_ms, newest-first, paginasi `limit` default 20/maksimum 50 dan `offset` maksimum 256 atas snapshot konsisten, respons tetap melalui cap 64 KiB existing. Panggilan list itu sendiri teraudit sesudah responsnya (perilaku dinyatakan pada test).
- Kedua nama ditambahkan ke `knownTools` dan hanya diiklankan bila store/ring terikat; assertion hitungan alat existing diperbarui (+2 alat T47.2). `get_slo_summary` terverifikasi tetap belum dikenal pada tranche ini.
- Uji: `observability_runs_events_test.go` (sukses pemilik dengan canary prompt/output/path/token tidak bocor, lintas-principal/role/tak dikenal/format salah semua denial identik, record panic metadata-only dengan kategori internal dan token absen, record timeout 150 ms dengan kategori deadline_exceeded, batas dan kedaluwarsa store termasuk clamp kapasitas, scoping event op-1 vs op-2 + proyeksi tanpa principal, paginasi newest-first termasuk efek pencatatan diri, batas limit/offset dan argumen filter ditolak, salinan dalam ring, iklan alat + konkurensi audit).
- Verifikasi: `go build`, `go vet`, `gofmt` bersih, `go test ./cmd/gotorch-mcp/... ./src/observability/... -count=1` → PASS; `CC=gcc go test -race ./cmd/gotorch-mcp/... -count=1` → PASS (Windows AMD64 lokal); cross-build `CGO_ENABLED=0` windows/amd64, linux/amd64, linux/arm64 untuk `cmd/gotorch-mcp` → lulus. Native Linux/ARM64 tetap milik CI saat push.

### T47.3 — SLO summary and failure semantics

- [x] Expose only SLOs already configured and declared by TASK_21/deployment config.
- [x] Return observation window, sample sufficiency, measurement source and status.
- [x] Distinguish missing data, insufficient samples, degraded and healthy states; never infer healthy from absent measurements.
- [x] Do not create new universal latency or availability thresholds.

**Acceptance:** SLO summaries can be independently reconciled with existing runtime telemetry source and are honest about sample/data gaps.

**Bukti T47.3 (2026-12-14):**

- Konfigurasi: field baru `slo_definitions` pada `RuntimeToolsConfig` (`runtime_policy.go`, `[]observability.SLODefinition` dengan JSON tag kontrak TASK_21 existing) tervalidasi startup di `validateSLODefinitions` — maksimum `MaxSLODefinitions=16`, setiap definisi lolos `SLODefinition.Validate()`, nama unik, dan penolakan bila fitur disabled (fail-closed, pesan error hanya memakai indeks posisi). `ReferenceSLOs()` tidak pernah diekspos otomatis; operator dapat mendeklarasikannya secara eksplisit lewat konfigurasi karena definisi yang sama lolos validasi yang sama (dibuktikan test).
- Alat: `get_slo_summary` (`cmd/gotorch-mcp/observability_slo.go`) mengevaluasi definisi terkonfigurasi dengan `observability.EvaluateSLOs` atas input yang dibangun hanya bila dibutuhkan — snapshot registry untuk SLO metrik, `collectRuntimeHealth` yang sama dengan `get_runtime_health` untuk SLO health, dan `CollectMemoryProfile` hanya bila ada SLO `memory_budget` (menghindari biaya `ReadMemStats` tanpa kebutuhan); kegagalan koleksi satu sumber meninggalkan input nil sehingga SLO terkait `insufficient_data`. Proyeksi per SLO membawa name/kind/description/state/value (dihilangkan saat insufficient/overflow)/objective/unit (dari evaluasi, atau unit ekspektasi per jenis/definisi metrik saat data kurang)/`window_seconds` konfigurasi/`source` (health/memory/metrics)/`exceeds_scale`; envelope membawa `collected_at`, `basis: snapshot_evaluation`, dan `available=false` + alasan eksplisit bila tidak ada SLO terdeklarasi. Nama alat ditambahkan ke `knownTools` dan hanya diiklankan pada jalur modern.
- Koreksi semantik metrik (diperlukan agar evaluasi dapat direkonsiliasi): pemetaan outcome di `recordRuntimeToolMetrics` kini memakai `reason`/`phase` klasifikasi audit — hanya `unauthorized`/`admission_denied` sebagai `denied`, `cancelled` tetap `cancelled`, kegagalan lain `error` — menggantikan mapping berbasis `decision` audit yang membuat label `error`/`cancelled` tidak pernah tercapai dan akan membuat SLO `error_rate` atas `gotorch_tool_calls_total` tidak jujur. Test T47.1 existing (success/denied) tetap lulus tanpa perubahan.
- Uji: `observability_slo_test.go` (tidak ada SLO terdeklarasi → unavailable tanpa bocoran ReferenceSLOs; SLO health tanpa worker/antrean berkapsitas → insufficient_data dengan unit ratio dan tanpa value; error_rate objektif ketat breached pada rasio tepat 0.25 dan objektif lenient met pada data yang sama; latensi insufficient sebelum pencatatan dengan unit seconds lalu terukur termasuk p95 bucket pertama 0.001; memori KV insufficient karena adapter MCP tidak memiliki akuntansi KV, resident tidak breached terhadap anggaran 2 GiB pada test; denial viewer/tak terautentikasi generik, argumen ditolak, legacy tidak mengiklankan; validasi deklarasi untuk duplikat, objektif invalid, selektor outcome pada error_rate, kind tak dikenal, >16 definisi, konfigurasi disabled, dan deklarasi eksplisit ReferenceSLOs). Dua assertion lama yang mengunci ketiadaan alat ini diperbarui.
- Verifikasi: `go build`, `go vet`, `gofmt` bersih, `go test ./cmd/gotorch-mcp/... ./src/observability/... -count=1` → PASS; `CC=gcc go test -race ./cmd/gotorch-mcp/... -count=1` → PASS (Windows AMD64 lokal); cross-build `CGO_ENABLED=0` windows/amd64, linux/amd64, linux/arm64 untuk `cmd/gotorch-mcp` → lulus. Native Linux/ARM64 tetap milik CI saat push.

### T47.4 — Security, cost and privacy verification

- [x] Test authn/authz, caller scoping, bounded ranges, pagination, output caps, concurrency and cancellation.
- [x] Test redaction using seeded prompt, completion, document, token, path and credential canaries.
- [x] Verify arbitrary metric names, labels, expressions, log contents and trace IDs cannot bypass the allowlist.
- [x] Measure additional query overhead; do not let MCP monitoring compete materially with inference.
- [x] Verify exporter failure or missing instrumentation does not break runtime or misreport values.

**Acceptance:** no sensitive canary is disclosed; monitoring calls remain bounded and fail safely.

**Bukti T47.4 (2026-12-14):**

- Suite verifikasi khusus `cmd/gotorch-mcp/observability_verification_test.go`: matriks authn/authz kelima alat (tanpa pemanggil, `Authenticated=false`, role salah → denial generik identik; operator sukses untuk alat proses), otorisasi per-alat (policy hanya mengaktifkan health membuat alat lain denied pada principal yang sama), scoping bersamaan run/event dua principal dengan metrik terbukti agregat proses, batas diterima tepat di batas (`limit` 1/50, `offset` 256) dan ditolak di luar batas, format run ID (panjang 31/33, non-hex, traversal, URL, kosong), argumen raksasa >64 KiB ditolak lapisan dispatch dengan penolakan ukuran, campuran konkuren 8 goroutine × 5 operasi observabilitas dengan ring memuat tepat panggilan teraudit pemanggil, bypass allowlist (nama metrik di luar allowlist, labels, query/expression PromQL, filter/trace_id/principal/tool pada event, argumen pada health/SLO, dan varian nama alat "Get_Runtime_Metrics"/spasi/prefix) semuanya ditolak skema ketat atau unknown tool.
- Cancellation: kelima handler kini memeriksa `ctx.Err()` di gerbang sesudah authz dan mengembalikan `request cancelled` generik tanpa data (test konteks sudah-batal pada kelima alat). Audit wrapper mengklasifikasikannya sebagai phase cancelled existing.
- Redaksi canary: prompt, completion/output, document, token gaya `sk-`, kredensial `password=`, dan path (`C:\canary\secret\model.gguf`) ditanam melalui inferensi nyata (backend palsu) dan record audit langsung yang melewati `Logger`; tidak satu pun muncul pada respons run summary, events, metrics, health, SLO, maupun record tersimpan di ring (basename path saja yang lolos redaksi TASK_21 sesuai kontraknya, segmen direktori tidak). Respons sinkron inferensi sendiri tetap mengembalikan output kepada pemanggilnya sesuai kontrak TASK_46 — pengecualian itu dinyatakan pada test, bukan disembunyikan.
- Kegagalan telemetri gagal-aman (`TestObservabilityFailureSafetyT474`): registry nil → metrik `available=false` dan SLO metrik `insufficient_data` (bukan error, bukan nol); label outcome di luar himpunan tertutup ditolak registry dan tidak pernah menjadi series; sink audit gagal pada tee tetap meneruskan salinan ke ring dengan kegagalan terhitung di `Logger.Stats()` dan hasil panggilan tidak berubah. Server baru tanpa instrumentasi: SLO error-rate dan memori KV sama-sama `insufficient_data`.
- Overhead terukur (`observability_bench_test.go`, host lokal Windows AMD64 Ryzen 5 5600G, Go 1.27.4 windows/amd64, `-benchtime=1000x`–`2000x`, `-count` 2–3): angka ns/op di host ini bernoise besar (baseline langsung pun berayun ~34–68 µs antar-run), sehingga bukti dicatat sebagai rentang — health ~14 µs/op (3000 B/op), metrics ~75–260 µs/op (~12.8 KB/op), events ~110–330 µs/op (~12.7 KB/op), run summary ~80 µs/op (~3 KB/op), SLO health ~46 µs/op (~4.6 KB/op), SLO memori ~4.6 ms/op (3340–3540 B/op; didominasi `ReadMemStats` dan hanya dibayar bila SLO `memory_budget` terkonfigurasi). Terhadap anggaran inferensi terbatasi (timeout detik dan kerja generasi CPU nyata), kueri observabilitas non-memori berada pada skala mikrodetik dan tidak bersaing material; jalur memori adalah satu-satunya biaya signifikan dan sudah digerbang per konfigurasi SLO. Dua temuan benchmark diperbaiki sebelum bukti: definisi metrik allowlist kini diindeks sekali per proses (bukan dibangun ulang per panggilan), dan `boundedAuditRing` diganti ring buffer sirkular O(1) pola `MemoryRecorder` — sebelumnya Emit menyalin seluruh isi ring pada kapasitas penuh (terukur ~183 KB/op pada benchmark overhead teraudit, kini ~5.6 KB/op). Satu flake test T47.3 yang ditangkap run race (p95 bucket bergeser 0.001→0.005 di bawah instrumentasi) dilonggarkan ke batas bucket awal ≤0.01 tanpa mengubah semantik yang dibuktikan.
- Verifikasi: `go build`, `go vet`, `gofmt` bersih; `go test ./cmd/gotorch-mcp/... ./src/observability/... -count=1` → PASS; `CC=gcc go test -race ./cmd/gotorch-mcp/... -count=1` → PASS (Windows AMD64 lokal); cross-build `CGO_ENABLED=0` windows/amd64, linux/amd64, linux/arm64 untuk `cmd/gotorch-mcp` → lulus; benchmark di atas PASS (smoke `-benchtime=1000x`–`2000x`). Native Linux/ARM64 tetap milik CI saat push.

### T47.5 — Documentation and verification

- [x] Document exact tools, roles, metric availability, units, windows, retention and privacy boundaries.
- [x] Update TASK_45/TASK_46 client configuration docs and TASK_21 integration references.
- [x] Add docs/internal/audit/TASK_47_AUDIT_T47.0.md and a final conformance/privacy record.
- [x] Run docs validation, unit/integration/race/security tests and relevant native platform CI.

**Acceptance:** deployed MCP monitoring behavior agrees with TASK_21 operational docs and declared authorization matrix.

**Bukti T47.5 (2026-12-14):**

- Halaman usage `docs/public/usage/{en,id,jp,zh}/cmd-gotorch-mcp.md` kini berisi bagian observabilitas yang setara di keempat bahasa: kelima alat persis terpasang dengan cakupan aksesnya, contoh konfigurasi yang sama diperbarui dengan kelima `tool_policies` dan contoh `slo_definitions`, semantik health (proyeksi tanpa dimensi yang tidak dimiliki proses, flag FD platform), metrik allowlist tiga dengan kind/unit/agregasi/basis kumulatif dan beda `available=false` vs nol tercatat, retensi run/event in-memory ter-clamp dan hilangnya saat restart, pembatasan run gagal yang tidak membawa `run_id`, proyeksi event allowlist, evaluasi SLO hanya terdeklarasi dengan jendela konfigurasi (bukan jendela bergulir terukur) dan `insufficient_data` yang tidak pernah menjadi `met`, serta batas privasi kelima alat termasuk biaya pengumpulan memori hanya bila SLO memori dideklarasikan.
- Referensi integrasi TASK_21: paragraf MCP ditambahkan pada `docs/public/usage/{en,id,jp,zh}/observability.md` yang menaut ke halaman usage `cmd-gotorch-mcp`, dan `docs/public/guides/SECURITY_REVIEW.md` memperoleh baris trust-boundary MCP observability tools pada tabel ringkasan serta paragraf pada bagian MCP runtime tools (proyeksi TASK_21 baca-saja, scoping pemanggil, tanpa mutasi/query bebas/trace lookup).
- Record konformansi final: `docs/internal/audit/TASK_47_CONFORMANCE_T47.5.md` memuat matriks alat persis, matriks otorisasi, semantik data per alat, bukti privasi/redaksi canary, rentang overhead terukur T47.4, inventaris test, hasil verifikasi penutup di bawah, dan risiko residual (retensi in-memory, basis kumulatif, tanpa klien MCP independen, review maintainer dan native CI yang masih terbuka).
- Verifikasi penutup sesi ini: `gofmt -l cmd/gotorch-mcp src/observability` bersih; `go vet ./cmd/gotorch-mcp/... ./src/observability/...` lulus; `go test ./... -count=1` → **PASS seluruh modul**; `CC=gcc go test -race ./cmd/gotorch-mcp/... ./src/observability/... -count=1` → PASS (Windows AMD64 lokal); `CGO_ENABLED=0 go build ./...` untuk windows/amd64, linux/amd64, linux/arm64 → lulus ketiganya; `powershell -NoProfile -File .github/scripts/validate-docs.ps1` → **lulus** setelah penyesuaian kata terlarang validator pada dokumen publik (istilah siklus hidup diekspresikan tanpa penanda perencanaan). Eksekusi native Linux AMD64/ARM64 tetap milik matriks CI kanonis saat push dan tidak diklaim di sini (AGENTS.md §6).

**Addendum review pasca-T47.5 (2026-12-14):** peninjauan adversarial ulang menemukan dan memperbaiki cacat kecil tanpa perubahan kontrak alat — penjaga kapasitas ring nilai-nol, init malas run store nilai-nol (anti panic map nil), penjaga panjang hasil `EvaluateSLOs` pada handler SLO, salinan pointer token run, pembalik event eksplisit, health yang kini hanya menghitung alias allowlist policy untuk Ready dan kedalaman antrean, test kelengkapan definisi allowlist metrik, dan penghapusan kode mati pada test cancellation. Detail per temuan pada `docs/internal/audit/TASK_47_CONFORMANCE_T47.5.md` §8; tidak ada temuan materiil lain pada otorisasi, scoping, redaksi, wiring audit di `main.go`, dan konsistensi dokumentasi.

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

- [x] T47.0 maps every tool to an existing TASK_21 source API and approved data class.
- [x] Only fixed, bounded, read-only queries are available.
- [x] Metrics include type/unit/window/availability and do not conflate missing with zero.
- [x] Health, run summaries, events and SLOs use caller scoping and redaction.
- [x] Prompt/completion/document/tool contents and secrets are not exposed.
- [x] Query cost, result size, range and concurrency are bounded.
- [x] Monitoring output reconciles with underlying TASK_21 data and has measured overhead.
- [ ] Security, privacy, race, docs and relevant native CI checks pass. (Security/privacy/race/docs checks pass lokal terbukti di T47.4–T47.5; cross-build tiga platform lulus lokal, tetapi eksekusi native Linux AMD64/ARM64 menunggu CI kanonis saat push — item ini tetap terbuka sampai bukti itu ada.)
- [ ] Maintainer review approves each exposed signal/tool.

**Status implementasi:** T47.0–T47.5 selesai dan terverifikasi sesuai bukti per-tranche; permukaan observabilitas tetap nonaktif kecuali operator mengaktifkan runtime tools dan mengotorisasi alat per-alat secara eksplisit. Penutupan akhir Definition of Done menunggu review maintainer per alat dan bukti native CI saat push.

**Planning status only:** TASK_47 is an MCP integration proposal. It does not mean observability instrumentation is missing or that a monitoring dashboard/service exists.
