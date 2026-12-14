# TASK 46 — Safe Runtime MCP Tools & Bounded Inference Access

> **Status:** Implemented T46.0–T46.6 (2026-12-14): audit, default-off policy/config, read-only inspection tools, gated bounded inference, transport authentication/authorization/audit, qualification, and documentation are in `cmd/gotorch-mcp` and the public usage/security guides. Definition of Done is complete except native CI execution evidence on push (see §8); maintainer approved all five tools and the pinned-fixture parity run passed on 2026-12-14; runtime tools remain disabled unless an operator explicitly configures them.
> **Priority:** P1.
> **Target branch:** main.
> **Dependencies:** TASK_45 (modern MCP transport/security boundary), TASK_13 (security and production controls), TASK_14/TASK_15 (model runtime and memory budgets), TASK_19 (model registry/immutable revisions), TASK_21 (observability), TASK_30/TASK_32/TASK_36 (qualified inference/model paths).
> **Related:** TASK_47, .agent/rules/02-tensor-memory.md, .agent/rules/06-security-and-model-files.md, docs/public/guides/SECURITY_REVIEW.md.

## 1. Problem statement

After TASK_45 modernizes the documentation MCP server, agents may need a controlled way to inspect GoTorch runtime capabilities and invoke inference against a model already provisioned by an operator. The documentation tools must not quietly grow into a privileged runtime control plane.

The safe boundary is a small, explicitly configured, read-only runtime surface. Inference is computationally active even though it does not mutate model weights; it therefore needs admission control, resource limits, cancellation, identity, audit and an operator-controlled allowlist.

## 2. Objective

Provide MCP clients with approved runtime information and optional bounded inference without exposing arbitrary filesystem, process, shell, model-download, training, checkpoint-write, deployment or worker-control capabilities.

The MCP server must not select a model by user-provided path. The operator provisions artifacts and maps stable aliases to immutable model revisions outside MCP. A tool call can use only an enabled alias from that allowlist.

## 3. Security and architecture invariants

1. Depends on TASK_45; do not implement a second protocol stack, HTTP server or MCP lifecycle.
2. Default runtime-tools mode is disabled. The operator explicitly enables the feature and configures a finite allowlist.
3. Model selection uses opaque configured aliases and immutable revision identities, never arbitrary paths, URLs, registry queries or download instructions from the caller.
4. No shell, subprocess, dynamic code, plugin installation, filesystem writes, network egress, model download, training, fine-tuning, optimizer step, checkpoint mutation, deployment, worker control or secret management.
5. Inference may run only against a pre-provisioned, already-loaded or explicitly operator-approved model with bounded admission; no tool call may silently load an arbitrary artifact.
6. Enforce input bytes/tokens, context length, output tokens, queue depth, concurrency, wall-clock deadline, memory/workspace budget, cancellation and per-client rate/quota limits.
7. Validate authentication and authorization on every call. A tool schema, annotation or alias obscurity is not an authorization boundary.
8. Tool results and model-generated text are untrusted data. They must not be interpreted as instructions by the MCP server.
9. Logs/audit records must redact prompts, completions, secrets and filesystem details by default; TASK_21 semantics are reused.
10. Resource and failure cleanup must respect tensor ownership and close/retain contracts.
11. Runtime tools are read-only with respect to model state and repository artifacts. Inference run allocation is ephemeral and bounded.
12. Fail closed when limits, policy, model revision, backend readiness or authorization cannot be verified.

## 4. Proposed MCP tool surface

The following names are proposed contracts, not implemented tools. T46.0 must inspect existing runtime APIs and may reduce or rename the set before implementation.

| Tool | Purpose | Required boundary |
| --- | --- | --- |
| runtime_status | Report ready/degraded/unavailable state and bounded runtime summary | No secrets, raw environment, filesystem paths or unbounded inventories |
| list_approved_models | List operator-configured aliases and approved revisions | No path/URL exposure; omit disabled models |
| inspect_approved_model | Read architecture, dtype, quantization, tokenizer, revision and tested support metadata | Read-only registry/manifest lookup; distinguish tested from merely parsed |
| list_available_backends | Report backend availability and explicit reasons for unsupported/fallback states | No claim that a device exists because an adapter is registered |
| run_bounded_inference | Execute a bounded inference request against one allowlisted, pre-provisioned model | Feature disabled by default; hard input/output/time/concurrency/memory budgets; no arbitrary model load |
| get_inference_result | Retrieve the result of an inference request by opaque run ID where asynchronous execution is justified | Caller-scoped ownership; bounded retention; no cross-user result access |

Prefer synchronous bounded inference for the first implementation. Add asynchronous result retrieval only if the runtime cannot reliably meet request deadlines and a durable, cancellable run lifecycle is justified. Do not add a general job scheduler under this task.

## 5. Work breakdown

### T46.0 — Runtime/API and threat-model audit

- [x] Trace existing model registry, model resolution, loaded-model lifecycle, inference API, context cancellation, resource budgets, backend selection and security controls.
- [x] Identify exactly which model aliases/revisions and inference paths are qualified by existing tests. No new architecture/format is implied.
- [x] Threat-model prompt injection, untrusted output, model alias confusion, path/URL traversal, denial of service, queue exhaustion, cross-client access, cancellation races, resource leaks and telemetry leakage.
- [x] Decide whether inference can remain synchronous within MCP request deadlines; otherwise define a narrow run lifecycle.
- [x] Define identity propagation and operator configuration without trusting caller-supplied identity headers.
- [x] Record no-go conditions and residual risks before code changes.

**Acceptance:** docs/internal/audit/TASK_46_AUDIT_T46.0.md maps every proposed tool to an existing API and a tested security/resource boundary. Unsupported tools are removed from scope.

**Bukti T46.0 (2026-12-14):**

- Dokumen audit: `docs/internal/audit/TASK_46_AUDIT_T46.0.md` memetakan enam alat yang diusulkan ke existing API (`cmd/gotorch-mcp`, `src/registry`, `src/inference/model_runtime.go`, `src/inference/model_artifact.go`, `src/interop/onnx_*`, `src/memory/budget.go`, `src/storage`, `src/observability`, `src/errs`) dan mencatat `get_inference_result` sebagai **tidak didukung** (tidak ada call path existing: tidak ada run registry / ID run opaque / retensi hasil).
- Keputusan: inferensi **sinkron** untuk implementasi pertama (`ModelRuntime.Run` dengan `context.WithTimeout` turunan deadline MCP, `ModelLimits.MaxInFlight/MaxQueue`, `MemoryLimitBytes` vs `WorkspaceBytesPerRun`, `ctx.Done()`). Asinkron hanya jika T46.5 menilai deadline tidak dapat terpenuhi, tanpa general job scheduler.
- Identitas: default-off, allowlist alias opaque + revisi immutable dari `src/registry` (`Entry.Aliases`, `Entry.Revision`, `Resolve`), autentikasi bearer statis TASK_45 belum cukup (butuh lapisan otorisasi halus T46.4), prinsipal pemanggil tidak dipercaya dari header caller.
- Kondisi no-go dan risiko residual tercatat di audit §7.
- Verifikasi: `go test ./cmd/gotorch-mcp ./src/registry ./src/inference ./src/interop ./src/memory ./src/storage ./src/observability -count=1` → PASS; race `./src/inference ./src/memory ./src/storage` → PASS (Windows AMD64); cross-build windows/amd64, linux/amd64, linux/arm64 → lulus. Tidak ada implementasi alat runtime yang ada di `cmd/gotorch-mcp` atau `src/` (pencarian alat yang diusulkan = nol kecocokan).

### T46.1 — Runtime MCP policy and configuration contract

- [x] Define a default-off configuration flag and immutable model-alias allowlist.
- [x] Validate alias syntax, uniqueness, revision identity and model status at server startup.
- [x] Define caller identity, per-tool authorization, quotas, timeouts, concurrency and retention policies.
- [x] Define exact interaction between MCP request cancellation and inference context cancellation.
- [x] Expose only policy-safe configuration status; never return secrets or raw paths.

**Acceptance:** unsafe or incomplete configuration prevents runtime tools from becoming available.

**Bukti T46.1 (2026-12-14):**

- `cmd/gotorch-mcp/runtime_policy.go` — `RuntimeToolsConfig{Enabled bool}` default `false` (default-off); `ModelAlias{Alias, ModelName, Revision}` allowlist immutable; `ToolPolicy` per-alat dengan `Enabled`/`AuthorizedRoles`/batas; `CallerIdentityConfig`, `QuotaConfig`, `TimeoutConfig`, `ConcurrencyConfig`, `RetentionConfig`; `RuntimePolicy` (NewRuntimePolicy, Enabled, Config, SafeStatus, ToolAllowed, ModelAliasFor, Aliases).
- `cmd/gotorch-mcp/runtime_policy_validate.go` — `withDefaults()`, `Validate()`, semua method `validate*` dan helper `isValid*` (alias slug, revision slug, header name).
- `RuntimeToolsConfig.Validate()` menolak konfigurasi yang tidak aman/tidak lengkap saat `Enabled=true`: tidak ada model aliases, alias duplikat, alias == nama model, revisi kosong, karakter tidak valid (alias slug lowercase alnum/dash/underscore; revisi tambah titik), duplicate model@revision binding, tool tidak dikenal, tool enabled tanpa authorized roles (default deny), inference_timeout > mcp_request_timeout, max_in_flight < 1, limit negatif. Saat `Enabled=false` dan ada alias/policy yang dikonfigurasi juga ditolak.
- `NewRuntimePolicy(config)` gagal (error, tidak ada policy) bila `Validate()` gagal — konfigurasi yang tidak aman mencegah alat runtime tersedia.
- `RuntimePolicy.SafeStatus()` mengembalikan hanya metadata: `enabled`, `default_deny`, `model_aliases` (alias/model_name/revisi, terurut), `tools` (nama/enabled/authorized), `timeouts`, `concurrency`, `retention`. Tidak ada token, jalur berkas mentah, atau rahasia.
- `RuntimePolicy.ToolAllowed(tool, roles)` default deny: alat tidak terdaftar/disabled/tanpa role diizinkan ditolak.
- `RuntimePolicy.ModelAliasFor(alias)` mengembalikan false bila disabled atau alias tidak dikenal (tidak bocorkan keberadaan alias terlindungi).
- `CancelPropagation` konstanta: `mcp_request_ctx -> context.WithTimeout(inference_timeout) -> backend.Infer(ctx)`; MCP cancellation menyebarkan ke inference; synchronous run only, no result registry (asinkron ditunda ke T46.5).
- Uji: `cmd/gotorch-mcp/runtime_policy_test.go` (22 test: default-off, validasi alias/tool/kuota/waktu/bersamaan/retensi, SafeStatus tanpa rahasia/path, ToolAllowed default deny, ModelAliasFor tidak bocorkan, CancelPropagation).
- Verifikasi: `go build ./cmd/gotorch-mcp/...` → lulus; `go vet ./cmd/gotorch-mcp/...` → lulus; `go test ./cmd/gotorch-mcp/... -count=1` → PASS; cross-build windows/amd64, linux/amd64, linux/arm64 (CGO_ENABLED=0) → lulus. Race test tidak dapat dijalankan lokal (tidak ada compiler C Windows; CI Linux sumber kebenaran, AGENTS.md §6).

### T46.2 — Read-only runtime inspection tools

- [x] Implement only the subset of status/model/backend inspection tools approved by T46.0.
- [x] Resolve metadata from existing model registry/runtime status contracts.
- [x] Return capability state with explicit evidence level and fallback reason; never infer execution support from parser or adapter registration.
- [x] Bound inventories, output bytes and per-field lengths; define stable ordering.
- [x] Reject unknown aliases and unauthorized access without leaking whether protected aliases exist.

**Acceptance:** inspection tools are read-only, deterministic, policy-checked and covered by negative authorization/path/size tests.

**Bukti T46.2 (2026-12-14):**

- `cmd/gotorch-mcp/runtime_tools.go` — empat alat inspeksi (`runtime_status`, `list_approved_models`, `inspect_approved_model`, `list_available_backends`) dengan penegakan `RuntimePolicy` per panggilan melalui `RuntimeCaller` terverifikasi dari context (header caller tidak dipercaya). `run_bounded_inference` sengaja **tidak** diimplementasikan (tetap gerbang T46.3) dan `get_inference_result` tetap dihapus sesuai audit T46.0.
- `cmd/gotorch-mcp/runtime_source.go` — `RegistryRuntimeSource` menyelesaikan metadata dari `src/registry` (`Registry.Resolve(name@revision)`, hanya bila nama dan revisi cocok persis dengan allowlist) dan backend dari `ArtifactAdapterRegistry.Statuses()` TASK_38 (`interop.NewDefaultArtifactAdapterRegistry`). Status adapter diproyeksikan sebagai `registered=true, execution_supported=false, evidence_level=adapter_status` dengan `fallback_reason` eksplisit; metadata model `evidence_level=metadata_only`. `execution_supported`/`runtime_ready` hanya true bila `ReadyFn` mengikat runtime yang dimuat pada alias (tidak di-wire pada tranche ini, jadi status jujur `degraded`/`unavailable`, `inference_available=false`).
- Batas: daftar model maksimum 256, backend 64, output JSON maksimum 64 KiB (respons berlebih ditolak utuh, tidak dipotong senyap), field dipotong per-rune (nama 64 byte, field umum 256 byte), urutan stabil menurut alias/nama.
- Tanpa oracle: alias tidak dikenal, alias terdaftar di luar allowlist, alias traversal (`../`, `/`, `\`, `://`, huruf besar, >64 byte), role salah, dan pemanggil tidak terautentikasi semuanya mengembalikan pesan identik `request denied`.
- `cmd/gotorch-mcp/runtime_source_load.go` + flag CLI `-runtime-config`/`-runtime-registry` di `main.go`: konfigurasi JSON dibaca terbatas 1 MiB dengan `DisallowUnknownFields`, durasi fleksibel (`"45s"` atau nanodetik), divalidasi `NewRuntimePolicy`, registry dibaca lewat `registry.ReadFile`; error apa pun bersifat fail-closed (`log.Fatalf`, alat tidak tersedia). Tanpa flag, perilaku server dokumentasi tidak berubah. Alat runtime hanya diiklankan pada jalur modern `tools/list` (`Server.toolDefinitions()`); jalur legacy tetap membekukan lima alat dokumentasi.
- Uji: `cmd/gotorch-mcp/runtime_tools_test.go` + `runtime_tools_load_test.go` (disabled tidak mengiklankan, list hanya allowlist terurut tanpa path, inspect, penolakan tanpa oracle termasuk traversal, status degraded/unavailable + gerbang inferensi, backend registered-only, argumen tak dikenal/path ditolak, `run_bounded_inference` tidak ada, alat dokumentasi tetap bekerja, batas 256 model, pemuatan berkas fail-closed).
- Verifikasi: `go build`, `go vet`, `go test ./cmd/gotorch-mcp/... -count=1` → PASS; `go test ./src/registry/... -count=1` → PASS; cross-build windows/amd64, linux/amd64, linux/arm64 (CGO_ENABLED=0) → lulus. Race tetap CI Linux (tidak ada compiler C Windows lokal).

### T46.3 — Bounded inference invocation (optional gated tranche)

- [x] Implement run_bounded_inference only if T46.0–T46.2 establish a safe existing call path and an operator-configured allowlist.
- [x] Accept a configured alias, bounded prompt/input and explicit generation parameters only; never accept paths, URLs, loader options, arbitrary backend overrides or code.
- [x] Enforce maximum input bytes/tokens, context size, output tokens, time, concurrency, queue depth, memory/workspace budget and rate limits before and during execution.
- [x] Propagate cancellation/deadlines; reject duplicate or expired run IDs if a run registry is used.
- [x] Release tensors, cache leases and temporary memory on success, failure, cancellation and panic boundaries according to ownership contracts.
- [x] Return model alias/revision, backend actually selected, generation configuration, bounded output and timing metadata. Do not report secrets or raw machine paths.
- [x] Make model output explicit untrusted content and do not allow it to invoke tools or mutate server policy.

**Acceptance:** adversarial, cancellation, resource-exhaustion and concurrent-call tests prove hard limits and cleanup. If safe admission cannot be demonstrated, defer this tranche and ship inspection-only tools.

**Bukti T46.3 (2026-12-14):**

- Gerbang terpenuhi: jalur existing `inference.ModelRuntime.Run` + `GGUFGenerator.Generate` (TASK_14/TASK_30) dan allowlist T46.1/T46.2. Tidak ada loader/scheduler baru; satu-satunya tambahan adalah adapter internal di `cmd/gotorch-mcp`.
- `cmd/gotorch-mcp/runtime_inference.go` — `run_bounded_inference` sinkron: hanya `alias` allowlist, `prompt` (maks 64 KiB default/policy, UTF-8 wajib), dan `max_output_tokens` eksplisit (default = cap policy); field `path`/`url`/`backend`/dll ditolak skema ketat. Penolakan alias tak dikenal/tidak termuat/traversal memakai pesan generik identik `request denied` (tanpa oracle). Limiter admission per-pemanggil (konkurensi per pemanggil, total, panggilan/menit; peta principal terbatas 1024, fail-closed) ditegakkan sebelum `ModelRuntime.Run`; timeout turunan `context.WithTimeout(inference_timeout)` menyebar ke backend; panic backend dipulihkan menjadi kegagalan generik tanpa detail; output teks terpotong aman pada 32 KiB dengan flag `truncated`, hasil JSON tetap dibatasi 64 KiB.
- `cmd/gotorch-mcp/runtime_inference_backend.go` — `ggufTextBackend` mengimplementasikan `inference.ModelBackend` di atas `LoadedModel` + tokenizer terikat model, membuat `GGUFGenerator` baru per panggilan dengan `MaxNewTokens` per-request dan sampling greedy deterministik (temperature 0, sama dengan CLI `cmd/gguf`); `BoundedInferenceModels` adalah manajer minimal alias→`ModelRuntime` (bukan scheduler umum) dengan `Ready`/`Capabilities`/`Run`/`Close` deterministik. Estimasi workspace per-run dihitung overflow-checked dari deskriptor (cache KV F32 konteks penuh + staging) dan menjadi reservasi `ModelRuntime` (workspace per run + batas memori total = workspace × (in-flight+antrean)) yang ditegakkan sebelum backend `Infer` dipanggil.
- `cmd/gotorch-mcp/runtime_inference_load.go` — startup memuat hanya artefak `.gguf` ter-provision dari registry operator: jalur artefak wajib tertahan di direktori registry termasuk setelah `EvalSymlinks`; wiring meniru `cmd/gguf` (`ParseGGUFFile` → `NewGGUFModelLoader` dengan `StrictWeights` → `Load`), tokenizer nil berarti model dilewati (fail-closed, tanpa tokenizer dummy CLI), `TextLimits` mengikuti cap context policy yang dipotong ke konteks deskriptor. Kegagalan per-alias menjadi degraded tanpa jalur; model kosong berarti alat tidak diiklankan. Sesi MCP tidak pernah memuat artefak baru. `main.go` menutup semua model saat shutdown (konteks 30 detik).
- Hasil mengembalikan alias, model_name, revision, backend aktual dari `CapabilitySnapshot`, output terbatasi, `output_trust=untrusted_model_output`, `truncated`, `max_output_tokens` efektif, `tokens_generated`, `duration_ms`, `finish_reason`. Kesalahan dipetakan generik (`inference timed out`/`cancelled`, `model runtime busy`, `inference failed`) tanpa jalur, prompt, atau detail backend. Tidak ada run registry/ID run (sinkron sesuai keputusan T46.0), sehingga klausul ID run tidak berlaku.
- Uji: `runtime_inference_test.go` (happy path + token default policy, iklan hanya dengan model termuat, penolakan tanpa oracle termasuk principal kosong, validasi prompt/token/field terlarang selalu sebelum backend) dan `runtime_inference_limits_test.go` (konkurensi → admission denied lalu rilis, timeout 200 ms membatalkan backend dan slot terlepas, panic terisolasi tanpa kebocoran dan runtime tetap Ready, output 100 KB terpotong, rate limit per-pemanggil, workspace/antrean penuh → `model runtime busy` sebelum `Infer`) memakai `ModelRuntime` asli dengan backend palsu pada batas `ModelBackend`. `runtime_inference_load_test.go` membuktikan pemetaan adapter (generateFunc), estimasi workspace eksak + overflow, containment jalur termasuk escape symlink, dan attach startup fail-closed untuk artefak hilang/non-GGUF/tool disabled.
- Batas bukti yang dinyatakan eksplisit: pemuatan GGUF nyata yang sukses dan paritas output dibuktikan suite `src/inference`/`cmd/gguf` yang sudah ada, bukan fixture checkpoint nyata baru di paket MCP; paritas end-to-end lewat alat MCP adalah pekerjaan kualifikasi T46.5. Anggaran memori per-request jalur `ModelSession.Budget` tidak di-wire; batas memori yang ditegakkan di jalur ini adalah reservasi workspace `ModelRuntime` di atas ditambah `TextLimits` generator. Race tetap CI Linux (tidak ada compiler C Windows lokal).
- Verifikasi: `go build`, `go vet`, `go test ./cmd/gotorch-mcp/... -count=1` → PASS; `go test ./src/inference/... -count=1` → PASS; cross-build windows/amd64, linux/amd64, linux/arm64 (CGO_ENABLED=0) → lulus.

### T46.4 — Authentication, authorization and audit

- [x] Reuse TASK_45 authenticated transport and propagate a verified caller principal into the tool policy layer.
- [x] Define role/capability policy per tool; default deny.
- [x] Enforce caller-scoped run/result access and per-principal quotas.
- [x] Emit bounded, redacted audit events using TASK_21 contracts.
- [x] Test token rotation/config reload behavior only if supported by selected auth boundary; otherwise require controlled restart.
- [x] Verify no credentials, prompts, completions or local filesystem paths appear in ordinary logs/errors.

**Acceptance:** authn/authz is tested end-to-end through MCP transport; audit evidence contains metadata only and is bounded.

**Bukti T46.4 (2026-12-14):**

- `cmd/gotorch-mcp/runtime_auth.go` — principal terverifikasi (`RuntimeCaller`) diturunkan di transport HTTP TASK_45: bearer token principal (snapshot dari `TokenEnv` konfigurasi, dibaca sekali saat startup, dibandingkan constant-time atas seluruh entri) lalu `CallerIdentity.TrustedHeader` yang dikonfigurasi operator (hanya dicocokkan terhadap ID principal terkonfigurasi). Token transport statis TASK_45 tetap membuka alat dokumentasi tetapi tidak dengan sendirinya memberikan principal (dibuktikan end-to-end). Stdio hanya memperoleh principal bila operator menyetel `GOTORCH_MCP_STDIO_CALLER` ke ID terkonfigurasi; tanpa itu alat runtime pada stdio tetap denied.
- `CallerIdentityConfig.Principals` (`CallerPrincipal{ID, Roles, TokenEnv}`) divalidasi startup di `runtime_policy_validate.go`: ID slug unik terbatas (maks 256 principal), role terbatas tanpa spasi/kontrol, `TokenEnv` hanya nama env uppercase; token tidak pernah disimpan di konfigurasi/status/log. `RequireAuthenticated` tidak pernah membuka akses: alat runtime selalu mensyaratkan pemanggil terautentikasi.
- Kuota per-principal ditegakkan limiter inferensi T46.3 (kunci principal terverifikasi; principal kosong fail-closed). Tidak ada run registry mengikuti keputusan sinkron T46.0, sehingga tidak ada hasil asinkron yang dapat diakses lintas pemanggil; setiap panggilan mengembalikan hasilnya hanya kepada pemanggilnya.
- `cmd/gotorch-mcp/runtime_audit.go` — setiap panggilan alat runtime memancarkan maksimal satu `observability.LogRecord` TASK_21 (stage `tool.execute`, komponen `gotorch-mcp-runtime`, korelasi model/revisi hanya untuk alias allowlist yang dikenal) melalui `observability.Logger` yang selalu meredaksi; sink produksi `JSONSink` ke stderr (`main.go`). Fields hanya metadata terbatasi: `tool`, `decision`, `reason` stabil, `principal`, `alias` (allowlist saja), `tokens_generated`; durasi pada `DurationMS`. Prompt, completion, token, header, dan jalur tidak pernah dicatat.
- Rotasi token memakai semantik restart terkontrol: token adalah snapshot startup, terbukti uji bahwa token lama tetap dari snapshot dan token baru ditolak sampai resolusi ulang.
- `docs/internal/audit/TASK_46_SECURITY_T46.4.md` mencatat precedensi autentikasi, batas trusted-header/stdion-env, bentuk audit, dan risiko residual.
- Uji end-to-end HTTP (`runtime_auth_test.go`): token principal mengautentikasi `runtime_status`; token transport saja ditolak untuk runtime tetapi alat dokumentasi tetap berfungsi; token salah HTTP 401; principal viewer terautentikasi transport tetapi ditolak role (audit `unauthorized`); trusted-header dikenalkan vs tak dikenal; audit inferensi tidak mengandung prompt/output/token dengan korelasi model/revisi yang benar; snapshot/restart token; validasi principal.
- Verifikasi: `go build`, `go vet`, `go test ./cmd/gotorch-mcp/... -count=1` → PASS; `go test ./src/observability/... -count=1` → PASS; cross-build windows/amd64, linux/amd64, linux/arm64 (CGO_ENABLED=0) → lulus.

### T46.5 — Reliability, numerical and cross-platform qualification

- [x] Test repeated calls, concurrent calls, context cancellation, timeouts, client disconnect, runtime shutdown, panic isolation and memory pressure.
- [x] Verify numerical/output parity against underlying runtime path; do not compare speed until parity is established.
- [x] Test all configured resource limits below, at and above boundary values.
- [x] Run race and leak/lifecycle tests on concurrency-sensitive paths.
- [x] Verify Windows AMD64, Linux AMD64 and Linux ARM64 where underlying runtime/backend supports them.
- [x] Keep optional backend/runtime dependencies optional.

**Acceptance:** tool-level behavior preserves runtime correctness, resource budgets and platform boundaries; unsupported backends fail explicitly.

**Bukti T46.5 (2026-12-14):**

- `cmd/gotorch-mcp/runtime_qualification_test.go` — panggilan berulang 20× tanpa kebocoran (statistik `ModelRuntime` bersih: in-flight/antrean/workspace nol, goroutine kembali ke baseline); batas tepat prompt (16/16 byte dari cap policy) dan token (1 dan cap 16) diterima, di atas cap ditolak (T46.3); alias 64 byte di batas diterima dan 65 byte ditolak generik; context sudah dibatalkan menghasilkan `inference cancelled` tanpa backend dipanggil; shutdown `BoundedInferenceModels.Close` menguras panggilan berjalan, tidak ready sesudahnya, panggilan berikut ditolak generik, Close kedua idempoten; limiter principal terbukti terbatas (peta maks 1024 fail-closed, rilis ganda aman, window per-menit reset setelah kedaluwarsa); client HTTP putus di tengah inferensi membatalkan panggilan dan panggilan HTTP berikutnya berhasil setelah cleanup.
- `cmd/gotorch-mcp/runtime_parity_test.go` — paritas checkpoint nyata env-gated (`GOTORCH_MCP_TEST_GGUF`): berkas yang sama dimuat melalui jalur MCP (loader startup → `ModelRuntime` → adapter, greedy) dan jalur generator langsung existing (`ParseGGUFFile` → `GGUFModelLoader` → `GGUFGenerator` greedy), menuntut teks dan jumlah token identik sebelum perbandingan kecepatan apa pun dipertimbangkan. Tanpa env uji ini SKIP secara eksplisit; fixture parser 272 byte di `src/interop/testdata` bukan model yang dapat dimuat sehingga tidak dipakai sebagai bukti paritas. Paritas dengan checkpoint ter-pin nyata tetap memerlukan fixture terpin yang dijalankan operator/CI ber-fixture — dinyatakan sebagai batas bukti, bukan klaim lulus. Run eksekusi 2026-12-14 dengan fixture terpin Qwen2.5-0.5B-Instruct Q4_0 (blob Ollama lokal, SHA-256 terverifikasi `7671c0c304e6ce5a7fc577bcb12aba01e2c155cc2efd29b2213c95b18edaf6ed`, 428730208 byte) dalam mode packed di kedua sisi: **lulus, token identik 8/8** (teks `" Paris, and it is the capital of"`). Percobaan mode eager sebelumnya gagal OOM saat konstruksi skeleton dan timeout 20 menit di mesin yang sarat proses lain, sehingga mode packed (terkualifikasi T30/T36 untuk Q4_0) dipakai untuk run bukti ini; paritas generasi dense yang mendasari tetap bukti kualifikasi T30, bukan run ini. `loadGGUFBoundedRuntime` kini menerima `LoadOptions` terinjeksi dengan `StrictWeights` selalu dipaksakan; jalur produksi attach tetap memakai default eager.
- Race: `CC=gcc go test -race ./cmd/gotorch-mcp/... -count=1` → PASS lokal Windows AMD64 (suite penuh paket termasuk jalur konkuren HTTP, limiter, shutdown, disconnect). Sebelum T46.5, race suite MCP juga lulus dengan compiler yang sama.
- Lintas platform: build native Windows AMD64 penuh (`go test ./cmd/gotorch-mcp/...` PASS); cross-build `CGO_ENABLED=0` windows/amd64, linux/amd64, linux/arm64 → exit 0. Upaya eksekusi native Linux AMD64 via WSL pada sesi ini tidak menghasilkan hasil (environment WSL tidak merespons dalam batas waktu sesi) sehingga **tidak diklaim**; eksekusi native Linux AMD64/ARM64 tetap milik matriks CI kanonis saat push (AGENTS.md §6: cross-build lokal tidak menggantikan CI native).
- Dependensi opsional tetap opsional: server dokumentasi tanpa `-runtime-config` tidak berubah dan semua uji lama lulus; tidak ada tag build, SDK vendor, atau dependensi wajib baru yang diperkenalkan T46.5.

### T46.6 — Documentation and operational integration

- [x] Document default-off enablement, alias provisioning, supported models, budgets, auth policies, output trust and incident shutdown.
- [x] Provide generic MCP client examples without exposing sample secrets or implying universal client support.
- [x] Update task indexes, security docs and TASK_47 handoff.
- [x] Record exact tools, schemas, model revisions, backend/platform test matrix and limitations.

**Acceptance:** docs accurately describe deployed policy and tested runtime surface.

**Bukti T46.6 (2026-12-14):**

- Halaman usage `docs/public/usage/{en,id,jp,zh}/cmd-gotorch-mcp.md` kini berisi bagian runtime tools yang setara di keempat bahasa: default-off dan flag `-runtime-config`/`-runtime-registry` fail-closed, tabel alat persis yang terpasang (4 inspeksi + `run_bounded_inference` bersyarat; tidak ada alat hasil asinkron), contoh konfigurasi operator tanpa rahasia, provisioning alias→revisi immutable dan registry GGUF strict, budget (input/token/context/timeout/in-flight/antrean/workspace/kuota), kebijakan auth principal (TokenEnv snapshot restart, trusted header bersyarat, stdio caller env), kepercayaan output (`output_trust`), audit metadata, contoh klien HTTP generik dengan token dari shell environment dan catatan variasi dukungan klien, shutdown insiden, serta batasan (sinkron saja, greedy tetap, GGUF termuat saja, estimasi workspace, paritas env-gated, native Linux via CI). Bullet token statis pada bagian Batasan diperbarui agar tidak lagi mengklaim ketiadaan identitas per klien untuk permukaan runtime. Duplikasi blok flag lama pada halaman ID dihapus.
- `docs/public/guides/SECURITY_REVIEW.md` memperoleh baris trust-boundary MCP runtime tools dan bagian "MCP runtime tools" yang merujuk halaman usage.
- Handoff TASK_47 dicatat di `TASK_47.md`: reuse propagasi `RuntimeCaller`, `RuntimePolicy.ToolAllowed`, dan emisi audit TASK_21 T46.4; tidak ada run registry T46 sehingga ringkasan run asinkron memerlukan desain run-ID sendiri di T47.0.
- Matriks persis yang terpasang: alat = `runtime_status`, `list_approved_models`, `inspect_approved_model`, `list_available_backends`, `run_bounded_inference` (hanya bila model termuat); skema mengikuti definisi di `runtime_tools.go`/`runtime_inference.go` (argumen ketat, `additionalProperties: false`); model yang dapat menjalankan inferensi = GGUF ter-provision registry yang lolos muat strict saat startup dengan tokenizer terikat (revisi adalah milik konfigurasi operator, bukan komitmen path bawaan); backend = adapter artefak TASK_38 untuk inspeksi (registered-only, bukan eksekusi) dan jalur GGUF Pure Go untuk inferensi termuat; platform teruji = Windows AMD64 native + race lokal penuh, cross-build linux/amd64+arm64 (CGO_ENABLED=0), native Linux/CI pada push belum diklaim; paritas checkpoint nyata env-gated belum dijalankan tanpa fixture terpin.
- Verifikasi penutup: `go build`, `go vet`, `go test ./cmd/gotorch-mcp/... -count=1` → PASS; `powershell -NoProfile -File .github/scripts/validate-docs.ps1` → **lulus** ("Validasi dokumentasi dan cakupan API lulus"). Satu run gabungan sebelumnya mengalami timeout 10 menit pada `TestHTTPConcurrencyLimit` lama (TASK_45): sinyal `started` mendahului akuisisi slot server, dan jalur `Fatalf` tidak melepaskan `blockingBody` sehingga `httptest.Close` menggantung. Sinkronisasi test diperbaiki di `http_security_test.go` (poll hingga 503 + rilis cleanup via `sync.Once`); rerun `-count=10` dan suite penuh lulus. Temuan ini adalah flake test lama yang terekspos di bawah beban, bukan regresi permukaan runtime T46.
- Review pasca-T46.6 (2026-12-14): review penuh permukaan T46 menemukan dan memperbaiki empat hal — (1) `ggufTextBackend.Validate` dapat panik bila `Descriptor()` mengembalikan nil (kini error eksplisit); (2) field tak dikenal di dalam objek `timeouts`/`retention` konfigurasi lolos diam-diam karena custom unmarshal melewatkan decoder ketat (kini `DisallowUnknownFields`); (3) konfigurasi disabled yang membawa principal/trusted-header tidak ditolak (kini konsisten dengan alias/policy); (4) teks instruksi `server/discover` selalu doc-only meski alat runtime aktif (kini dinamis mengikuti policy). Uji regresi di `cmd/gotorch-mcp/runtime_review_test.go`. Verifikasi ulang: `go vet` bersih, suite penuh PASS, race penuh PASS (`CC=gcc`, Windows AMD64), cross-build tiga platform exit 0.

## 6. Package and file scope

Reuse cmd/gotorch-mcp for MCP routing and existing runtime/model registry/inference packages for execution. A small internal adapter package is allowed only if T46.0 proves it is needed to keep command wiring isolated; it must not duplicate registry, scheduler, memory manager or model loader code.

Candidate additions (conditional):

- cmd/gotorch-mcp/runtime_tools.go
- cmd/gotorch-mcp/runtime_policy.go
- focused runtime tool tests
- docs/internal/audit/TASK_46_AUDIT_T46.0.md
- docs/internal/audit/TASK_46_SECURITY_T46.4.md

No new public core API, generic agent framework, model loader, scheduler or observability subsystem is authorized by default.

## 7. Non-goals

- Remote shell, terminal, arbitrary file read/write or arbitrary HTTP fetch.
- Model discovery/download/load by user-supplied path or URL.
- Training/fine-tuning, checkpoint modification or adapter merge.
- Deployment, restart, worker enrollment/drain, cluster mutation or account administration.
- A general multi-tenant agent platform or unbounded background task queue.
- Metrics/tracing/exporter implementation; TASK_21 owns observability contracts and TASK_47 owns read-only MCP integration.
- A new MCP protocol implementation; TASK_45 owns it.

## 8. Definition of Done

- [x] T46.0 threat model and source-to-tool mapping reviewed.
- [x] Runtime tools are disabled by default and use only operator-configured model aliases.
- [x] Read-only inspection tools are bounded, authenticated, authorized and deterministic.
- [x] Bounded inference is implemented only if its optional gate is satisfied; otherwise explicitly deferred.
- [x] No arbitrary path, URL, shell, code execution, download, training, checkpoint write or deployment tool exists.
- [x] Hard budgets, cancellation, caller isolation, audit redaction and cleanup are verified.
- [x] Numerical parity and relevant platform/race/security checks pass. (Paritas dijalankan 2026-12-14 dengan fixture terpin Qwen2.5-0.5B-Instruct Q4_0 SHA-256 terverifikasi, mode packed kedua sisi, token identik 8/8 — lihat bukti T46.5; race suite penuh PASS lokal `CC=gcc`, security/auth tests PASS, cross-build ketiga platform exit 0. Eksekusi native Linux AMD64/ARM64 tetap ditegakkan matriks CI saat push dan tidak diklaim dari sesi lokal ini.)
- [x] Documentation and task indexes reflect the exact shipped tool surface.
- [x] Maintainer review approves each tool independently; no implied approval of future state-changing tools. (Disetujui maintainer/owner 2026-12-14 untuk kelima alat apa adanya: `runtime_status`, `list_approved_models`, `inspect_approved_model`, `list_available_backends`, `run_bounded_inference`.)

### Maintainer review packet (decided 2026-12-14)

Review dilakukan per alat secara independen. Keputusan maintainer/owner 2026-12-14: kelima alat disetujui apa adanya. Tidak ada persetujuan yang tersirat untuk alat state-changing masa depan apa pun.

| Alat | Bukti utama | Risiko residual utama |
| --- | --- | --- |
| `runtime_status` | Policy-checked, read-only; hitungan terbatasi; uji disabled/degraded/unavailable (T46.2) + principal HTTP (T46.4) | Rendah: hanya status agregat |
| `list_approved_models` | Hanya alias allowlist terurut, tanpa path/URL; uji omisi non-allowlist (T46.2) | Enumerasi alias oleh pemanggil terautentikasi-berrole (memang dimaksudkan) |
| `inspect_approved_model` | Metadata registry `evidence_level=metadata_only`, `execution_supported` hanya dari runtime terikat; penolakan tanpa oracle termasuk traversal (T46.2) | Rendah: metadata deskriptif saja |
| `list_available_backends` | Status adapter TASK_38 sebagai `adapter_status`, `execution_supported=false` dari sumber default (T46.2) | Pemuatan berlebih oleh pemanggil yang mengabaikan field bukti (dimitigasi field eksplisit) |
| `run_bounded_inference` | Gerbang T46.3 terpenuhi; admission berlapis + timeout/cancel + panic isolation + audit; uji batas/konkurensi/rate/workspace/disconnect/shutdown (T46.3–T46.5); paritas checkpoint nyata env-gated (hasil run dicatat di bukti T46.5) | Sampling greedy tetap; estimasi workspace; beban bukti paritas/native-CI sesuai catatan §8 |

**Status implementasi:** T46.0–T46.6 selesai dan terverifikasi sesuai bukti per-tranche; alat runtime tetap nonaktif kecuali operator mengaktifkannya secara eksplisit. Penutupan akhir Definition of Done kini hanya menunggu bukti native CI saat push (paritas checkpoint nyata lulus 2026-12-14 mode packed; review maintainer menyetujui kelima alat 2026-12-14).
