# TASK 17 — Distributed Inference Gateway & Serving Control Plane

> **Status:** In progress — T17.0–T17.6 are implemented; T17.7 separate-physical-host execution and remote-worker authentication/transport-security qualification remain open. Loopback and WSL2 evidence do not qualify a two-host deployment.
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

- [x] Audit existing inference sessions, CLI, model registry, distributed worker identity, TCP/mTLS transport, resource limits and observability contracts.
- [x] Define control plane versus data plane responsibilities.
- [x] Define local-only, single-host multi-process and multi-host deployment topologies.
- [x] Define API versioning, request/response schemas, error mapping and compatibility statement.
- [x] Specify model/worker capability advertisements and the evidence required before routing.

**Acceptance:** a topology and API contract distinguishes local serving, multi-process routing and verified multi-host serving.

**Evidence (2026-12-07):** audit di `docs/internal/audit/TASK_17_AUDIT_T17.0.md` — inventaris terverifikasi per kontrak existing (sesi `Session`/`ModelSession` berbatas+budget, `TextGenerator`/`GGUFGenerator` Generate+Stream, `rag.Embedder` adapter-only, registry lokal digest, `distributed` Identity/Transport/Authenticator/TCP-TLS/`ResourceLimits`, observability `MemoryObservability`; HTTP inference server **belum ada sama sekali** — HTTP existing hanya MCP docs + klien tool workflow), pembagian control/data plane, tiga topologi (local-only yang boleh diklaim T17.1; single-host multi-process; multi-host mTLS hanya setelah bukti host terpisah T17.6), kontrak API beku (versi path `/v1`, subset endpoint + parameter diabaikan yang dinyatakan, request ID, limit eksplisit, semantik terminal SSE, tabel pemetaan error sentinel→HTTP tanpa membocorkan teks backend), bukti lima lapis yang wajib sebelum routing (identitas, model termuat+digest cocok, operator terpenuhi, reservasi memori, lease segar — metadata saja tidak cukup), trust boundary, fixture bernama (`gateway_local`, `gateway_malformed`, `gateway_stream_cancel`, `gateway_limits`), dan keputusan per subtask. Tidak ada perubahan kode pada item ini; P21-002/P21-003 tetap menunggu T17.1.

### T17.1 — HTTP inference API

- [x] Implement versioned /v1/models, /v1/chat/completions and /v1/embeddings subsets only where the underlying model task is supported.
- [x] Add health, readiness and bounded diagnostics endpoints.
- [x] Implement JSON request validation, request IDs, structured errors and maximum body/token limits.
- [x] Implement Server-Sent Events (SSE) streaming with cancellation, terminal event semantics and disconnect cleanup.
- [x] Keep chat, text completion and embedding capabilities distinct in model metadata and routing.

**Acceptance:** documented endpoints pass schema, malformed-request, cancellation and streaming integration tests.

**Evidence (2026-12-07, Windows AMD64):** paket baru `src/gateway` (stdlib `net/http` saja) mengimplementasikan kontrak T17.0: `GET /healthz` (tanpa auth), `/readyz` (503 bila nol model), `/diagnostics` terbatas; `GET /v1/models`(+`/{id}`) dengan kapabilitas chat/embeddings terpisah; `POST /v1/chat/completions` (assembly prompt deterministik `role: content` + cue assistant, hanya pesan string system/user/assistant, parameter sampling diakui lalu diabaikan dengan `n≠1`/field tak dikenal ditolak, `max_tokens` dengan default+cap eksplisit); `POST /v1/embeddings` (input string/array, hanya `encoding_format=float`, `dimensions` harus sama persis dengan output backend). Semua request divalidasi ketat (body terbatas `MaxBytesReader`, tipe JSON, role/konten, rentang), membawa `X-Request-Id` (klien bila valid, selain itu `req-<n>`), dan error memakai satu bentuk JSON terstruktur dengan pesan generik statis per tabel T17.0 (400/401/404/413/429/499/502/500) yang tidak pernah membocorkan prompt/teks backend — dibuktikan test. SSE: satu chunk per delta, chunk final `finish_reason`, lalu `[DONE]`; kegagalan backend di tengah stream menjadi event `error` tanpa `[DONE]`; disconnect klien membatalkan context backend dan server tetap melayani request berikut (test server HTTP nyata). Adapter backend yang dikapalkan: `TextGeneratorBackend` (`inference.TextGenerator`, diuji end-to-end dengan fixture forward+tokenizer), `GGUFBackend` (`inference.GGUFGenerator`; cap tokennya dari konstruksi, dinyatakan eksplisit), `FuncChatBackend`, `RagEmbedderBackend` (`rag.Embedder`, diuji dengan HashEmbedder referensi), `FuncEmbedBackend`. Token bearer opsional (banding waktu-konstan, env di executable) adalah gerbang transisi — auth/scopes/kuota penuh tetap T17.5. Executable baru `cmd/gateway` menyajikan satu model GGUF lokal (tokenizer wajib dari metadata; tanpa fallback demo) dengan shutdown graceful. Dibuktikan `src/gateway/gateway_test.go` (schema, 11 kasus malformed, limit→429 tanpa bocoran, stream sukses/gagal/disconnect, embeddings, auth, adapter) dan `cmd/gateway/main_test.go` (validasi flag/load); `go test ./src/gateway ./cmd/gateway -count=1`, race `CC=gcc`, vet, cross-build `CGO_ENABLED=0 GOOS=linux GOARCH=arm64`, dan validator docs lulus. Batas jujur: jalur GGUF sukses-muat tidak diuji integrasi di paket ini (fixture GGUF tidak ada di gateway test; generatornya sendiri teruji di `src/inference`), routing/registrasi worker belum ada (T17.2+), dan klaim tetap local-only. Item ini memenuhi P21-002 dan P21-003.

### T17.2 — Worker registration and model capability directory

- [x] Define worker registration, heartbeat, lease/expiry, identity and versioned capability descriptors.
- [x] Advertise model revision, architecture, tokenizer, quantization, operator set, context limits, platform, memory budget and concurrency.
- [x] Reject stale, unverifiable or incompatible worker capabilities.
- [x] Define model load/unload state and readiness gates separate from process liveness.
- [x] Integrate existing distributed identity and authentication without leaking network types into model packages.

**Acceptance:** only healthy workers with a matching executable model capability are eligible for a request.

**Evidence (2026-12-07, Windows AMD64):** `src/gateway/descriptor.go` + `src/gateway/workers.go` menambahkan `Directory`: `CapabilityDescriptor` berversi skema 1 (revisi, arsitektur, tokenizer, kuantisasi, operator ternormalisasi, batas konteks, platform `os/arch`, byte memori, konkurensi maksimum, tasks chat/embeddings) dengan validasi token/limit ketat dan `Digest()` SHA-256 kanonis; `Register` mewajibkan (bila dikonfigurasi) autentikasi worker yang identitasnya cocok (`StaticTokenAuthenticator` waktu-konstan, atau adapter `DistributedPeerAuthenticator` atas `distributed.Authenticator` existing) **dan** persetujuan `Verifier` aplikasi yang wajib ada (`PinnedRevisionVerifier` dikapalkan sebagai pemeriksaan pin revisi lokal; verifikasi digest+loader penuh tetap milik verifier aplikasi) — descriptor tak terverifikasi atau tak valid tidak pernah tersimpan. Lease heartbeat (default 15s selaras `distributed.ResourceLimits`) dengan jam terinjectable: lease kedaluwarsa membuat record tidak eligible, heartbeat sesudahnya ditolak dan record dihapus, `SweepExpired` membersihkan massal. State model `loading→ready→draining→unloaded` adalah gerbang terpisah dari liveness: registrasi mulai `loading`, hanya `MarkReady` yang menjalankan ulang verifier dan membuat eligible; transisi invalid ditolak, re-registrasi mengembalikan ke `loading`. `Eligible(query)` mengembalikan hanya descriptor ready+lease segar yang cocok (model/task/konteks/memori/platform/operator wajib) terurut worker/model/revisi. Integrasi distributed tanpa kebocoran tipe jaringan ke paket model: `WorkerIdentityFromDistributed` memetakan `distributed.Identity` (hanya WorkerID; semantik rank/world tidak ikut) dan gateway yang mengimpor distributed, bukan sebaliknya. Dibuktikan `src/gateway/workers_test.go` (gerbang ready vs liveness, lease heartbeat/expiry/sweep deterministik via jam palsu, penolakan tak terverifikasi/tak terautentikasi/skema masa depan, 16 kasus validasi descriptor, filter kelayakan+urutan, verifikasi ulang di MarkReady, digest, konkurensi) — `go test ./src/gateway -count=1`, race `CC=gcc`, vet, cross-build, validator docs lulus. Batas jujur: direktori adalah gerbang kelayakan, bukan routing — pemakaian `Eligible` untuk routing request lokal-dulu adalah T17.3; tidak ada bukti kapabilitas yang dapat diverifikasi sendiri oleh direktori (digest artefak/loader adalah pekerjaan Verifier aplikasi), dan authenticator nil hanya untuk mode lokal in-process yang dinyatakan. Item ini memenuhi P21-004.

### T17.3 — Scheduling, batching and backpressure

- [x] Implement local-first routing and explicit remote-worker routing policies.
- [x] Route by model identity/revision, task, context, quantization compatibility, memory reservation and worker load.
- [x] Add bounded FIFO/fair queues, admission control, deadlines and overload responses.
- [x] Add compatible dynamic batching and prefill/decode scheduling only after correctness tests.
- [x] Add worker draining, graceful shutdown and in-flight request completion/cancellation.
- [x] Define retry, failover and duplicate-request handling for each API operation.

**Acceptance:** overload and worker failure remain bounded and observable; no request is routed to an incompatible model.

**Evidence (2026-12-07, Windows AMD64):** `src/gateway/routing.go`+`dispatch.go` menambahkan `Router` (dispatcher goroutine tunggal, opsional lewat `Config.Router`/`Server.SetRouter` — tanpa router, perilaku langsung T17.1 tidak berubah): kebijakan `local_first` (default), `local_only`, `workers_only` (eksplisit), `least_loaded`; dispatch mencocokkan model/task lewat `Directory.Eligible` (termasuk filter kuantisasi baru) plus backend lokal, platform, batas konteks, operator wajib, dan kecocokan memori estimasi, lalu memilih kandidat rasio beban terendah (tie-break deterministik). Job yang tidak dapat dieksekusi segera masuk antrean fair terbatas (round-robin per QueueKey, cap total+per-key; penuh → `ErrQueueFull` yang juga membungkus `ErrResourceExhausted` → HTTP 429) dan menghormati deadline context selama antre (job kedaluwarsa tidak pernah dieksekusi); tidak adanya kandidat sama sekali ditolak segera sebagai `ErrNoEligibleWorker` (HTTP 503), bukan antre tanpa akhir. Reservasi per worker menghitung slot konkurensi dan estimasi byte. Retry/failover eksplisit per operasi: embeddings boleh retry ke worker lain; chat hanya bila `Idempotency-Key` ada dan tidak pernah setelah delta stream pertama; kunci non-stream duplikat bergabung ke satu eksekusi berjalan atau mengembalikan cache terbatas (HTTP header `Idempotency-Key` didukung), kunci stream single-use (reuse 409). `BeginDrain` direktori langsung mengeluarkan worker dari kandidat sementara job berjalan tetap selesai; `Router.Stop` membatalkan antrean, membatasi job berjalan lewat context-nya, dan menolak submisi baru. `EmbedBatcher` (batch.go) mengkoalesensi embed satu-input konkuren per backend (flush ukuran/jendela, item batal dikeluarkan sebelum backend) dan terintegrasi ke router; **batching generation dan penjadwalan prefill/decode tidak diklaim** karena kontrak backend chat saat ini tidak mengekspos pemisahan itu — item bersyarat ini dipenuhi sejauh yang dapat dibuktikan tanpa memalsukan batching sekuensial. Observabilitas: `Router.Stats` (submitted/completed/failed/pending). Selama pengembangan race detector menemukan dan test kini mengunci dua bug nyata: rotasi fair yang hilang saat kunci baru masuk setelah dispatch pertama (diperbaiki dengan state `lastKey`, test round-robin deterministik) dan `signalLocked` yang dipanggil tanpa mutex di jalur cancel (diperbaiki, semua pemanggil kini berdisiplin kunci terverifikasi). Dibuktikan `src/gateway/routing_test.go`: local-first/spill saat lokal jenuh, workers-only HTTP + 503, antrean penuh 429 tanpa eksekusi berlebih, fairness antar-key terdeterministik, deadline antre, retry/failover/dedup/stream-tanpa-retry, memori+kuantisasi, drain+Stop, batcher (ukuran/jendela/cancel) dan koalesensi router; `go test ./src/gateway ./cmd/gateway -count=1`, race `CC=gcc -count=3`, vet, cross-build, validator docs lulus. Batas jujur: `WorkerExecutor` adalah titik adapter aplikasi — tidak ada protokol worker antar-proses yang dikapalkan di subtask ini (transport nyata + multi-proses adalah T17.4/T17.6), dan `/v1/models` tetap dari registry statis server. Item ini memenuhi P21-005 dan P21-006.

### T17.4 — Streaming and session coordination

- [x] Stream tokens/results from worker to gateway with bounded buffers and backpressure.
- [x] Propagate cancellation, deadline and client disconnect to the active worker.
- [x] Define affinity for KV-cache/session state and behavior when a worker becomes unavailable.
- [x] Prevent a retry from silently restarting a generation unless the API explicitly permits restart semantics.
- [x] Add concurrent stream, slow-client, disconnect and worker-loss tests.

**Acceptance:** stream termination releases all request, worker and KV-cache resources.

**Evidence (2026-12-07, Windows AMD64):** stream router kini melewati `streamPipe` berbatas (`streampipe.go`: item+byte, default 16/256KiB, dapat dikonfigurasi di `RouterConfig`) dengan goroutine relay ke Emit/SSE pemanggil — produser executor memblokir saat buffer penuh (backpressure terukur: konsumen macet → tepat 3 emit diterima untuk buffer 2 + 1 di tangan relay, eksekusi belum selesai), dan kegagalan Emit relay membatalkan pipeCtx sehingga produser berhenti (error relay dilaporkan, bukan `context.Canceled` generik). Cancellation/deadline/disconnect terpropagasi ke context executor (dibuktikan fake executor melihat ctx error pada cancel dan pada timeout, lalu slot worker bebas dan job berikut berjalan). Afinita sesi: `RouteRequest.SessionID`/`X-Session-Id` diteruskan ke `WorkerExecutor.Chat/ChatStream` (tanda tangan diperbarui; backend lokal stateless mengabaikannya secara dinyatakan), router mempreferensikan worker sukses terakhir selama masih eligible+ber-slot (TTL 5 menit dapat dikonfigurasi, eviksi FIFO berbatas, hanya dicatat pada sukses); worker afinita yang draining/kedaluwarsa dilewati dan sesi failover ke worker lain **tanpa migrasi state KV** — job baru mulai dari transkrip request, dan afinita mengikuti eksekusi suksesnya. Restart stream: kegagalan setelah delta pertama tidak pernah di-retry kecuali izin eksplisit (`AllowStreamRestart`/`X-Gateway-Allow-Restart: true`), yang mengulang dari awal secara terlihat (deltas `[partial ok]`, attempts=2 terverifikasi). Worker hilang di tengah stream: job yang sudah ter-dispatch tetap menyelesaikan di worker itu (drain+expiry di tengah jalan tidak membatalkan), job berikutnya tidak eligible. Terminasi stream (sukses/gagal/cancel/disconnect/error Emit) melepas slot konkurensi, reservasi memori, entri antrean, dan goroutine relay (relay wajib bergabung sebelum `executeStream` kembali) — dibuktikan tiap jalur dengan job berikut yang berjalan di worker yang sama dan `Stats.Pending==0`. Dibuktikan `src/gateway/routing_stream_test.go` (backpressure konsumen lambat, cancel+deadline, error Emit menghentikan produser, afinita lengket+drain failover+TTL, restart eksplisit, worker-loss, header HTTP) di atas suite T17.1–T17.3; `go test ./src/gateway ./cmd/gateway -count=1`, race `CC=gcc -count=2`, vet, cross-build, validator docs lulus. Batas jujur: afinita adalah routing-level — reuse KV nyata bergantung executor yang menghormati sessionID (executor lokal stateless tidak menggunakannya), tidak ada protokol worker antar-proses yang dikapalkan, dan restart stream yang diizinkan mengulang output dari awal secara terlihat oleh klien. Tidak ada item P21 terpisah untuk T17.4 (P21-003 sudah dicakup SSE T17.1; koordinasi stream ini adalah pendalaman T17.3).

### T17.5 — Authentication, isolation and security

- [x] Define client authentication, key rotation, scopes and per-tenant quotas.
- [x] Authenticate worker identities and authorize worker registration, health and control-plane actions.
- [x] Enforce TLS/mTLS for remote worker communication and secure defaults for network listeners.
- [x] Add rate limits, request budgets, abuse controls and bounded error messages.
- [x] Isolate tenant model access, retrieval metadata and workflow state.
- [x] Add audit events without collecting raw prompts, documents, tokens or secrets.
- [x] Threat-model SSRF, prompt injection, malicious model metadata, oversized streams and unauthenticated worker injection.

**Acceptance:** unauthorized clients/workers cannot access model or control-plane capabilities, and security tests cover the declared threat model.

**Evidence (2026-12-07, Windows AMD64):** `src/gateway/security.go` menambahkan keamanan T17.5: `StaticClientAuthenticator` atas API key ter-hash (banding waktu-konstan, jendela overlap rotasi current+previous dengan `PreviousValidUntil`, `NotBefore`/`ExpiresAt`, scopes `models:read|chat:create|embeddings:create|diagnostics:read` ditegakkan per-endpoint dengan 403 `insufficient_scope`; token legacy `AuthToken` dipertahankan sebagai identitas semua-scope untuk kompatibilitas T17.1; `/healthz` tetap terbuka). Kuota tenant (`tenantLimiter` token-bucket + maks konkurensi per tenant/key, jam terinjectable) diterapkan di chat/embeddings dengan 429+`Retry-After`. ACL `TenantModels` menyembunyikan/menolak model di luar daftar tenant (404 di models-by-id, 403 di inference) dan identitas tenant menjadi QueueKey router sehingga satu tenant tidak dapat membuat antrean fair tenant lain kelaparan; isolasi retrieval tetap di filter `rag.tenant_id` dan state workflow tetap di checkpoint store tenant-keyed (T16.2) — dinyatakan sebagai batas, bukan diimplementasikan ulang di gateway. Worker control-plane (register/heartbeat/ready/drain/unload/deregister) terautentikasi bila authenticator dikonfigurasi dan identitas wajib cocok WorkerID (T17.2), kini dengan test injeksi eksplisit (token kosong/salah/worker-lain pada register/heartbeat/ready semuanya `ErrWorkerUnauthorized`, tidak ada yang tersimpan). TLS: `ServerTLSConfig`/`ClientTLSConfig` (minimum TLS 1.2; CA klien → `RequireAndVerifyClientCert` mTLS) dengan handshake nyata teruji di loopback (tanpa sertifikat klien gagal, dengan sertifikat lolos); `cmd/gateway` menolak plaintext non-loopback tanpa flag TLS kecuali `-allow-plaintext` eksplisit. Audit: `AuditEvent` tanpa field payload (waktu, request ID, tenant/key atau worker ID, aksi, model, outcome) diekspos lewat `Config.AuditSink` server dan `DirectoryOptions.AuditSink` (semua aksi worker) — test membuktikan prompt dan secret (klien maupun worker) tidak muncul di event ter-encode. Threat model dinyatakan di halaman usage `gateway` (klien tak tepercaya→body terbatas/validasi ketat/pesan error statis; worker tak tepercaya→auth+verifikasi+lease; metadata jahat→charset ID ditolak termasuk `../`/URL; injeksi prompt adalah lapisan model dengan label data tak tepercaya di rag/workflow dan tanpa pencatatan prompt; SSRF→gateway tidak men-dial keluar sama sekali, executor aplikasi wajib allowlist seperti HTTP tool workflow). Dibuktikan `src/gateway/security_test.go` (rotasi/jendela, limiter, scopes+ACL+kuota+audit HTTP, injeksi worker, TLS/mTLS handshake, ID jahat); `go test ./src/gateway ./cmd/gateway -count=1`, race, vet, cross-build, validator docs lulus. Item ini memenuhi P21-007.

### T17.6 — Operations and multi-node verification

- [x] Expose request latency, queue wait, TTFT, tokens/sec, batch size, active streams, worker health, memory budgets and routing decisions.
- [x] Provide graceful startup/shutdown, worker drain, configuration validation and operational runbooks.
- [x] Add multi-process tests using real OS processes and the existing transport abstractions.
- [x] Add opt-in multi-machine tests with explicit host configuration, mTLS and reproducible model fixtures.
- [x] Test node loss, network partition, slow worker, corrupt response, queue saturation and gateway restart.
- [x] Publish the topology actually tested; a loopback test is not multi-node evidence.

**Acceptance:** multi-host capability is claimed only after the multi-machine harness passes on separate hosts and operational failure behavior is documented.

**Evidence (2026-12-07, Windows AMD64):** `src/gateway/metrics.go` menambahkan `Router.Metrics()` (counter submitted/completed/failed/pending, pick lokal/worker/afinita, agregat per workerState: aktif/puncak konkurensi, reservasi vs deklarasi memori, token + tokens/sec turunan, rata-rata durasi eksekusi/TTFT/waktu-tunggu-antrean dari jam router) dan `/diagnostics` kini mengekspos `router` metrics plus daftar `workers` direktori (state, expired, platform, memori, konkurensi; cap 1000 dengan flag truncated) — tanpa payload. Protokol worker HTTP nyata dikapalkan (`src/gateway/worker.go`: `HTTPWorkerExecutor` client JSON/SSE berbatas dengan token opsional dan `*http.Client` pemanggil untuk TLS/mTLS, `NewWorkerHandler` server `/worker/chat|stream|embed` dengan token+limit body; kegagalan transport/respons korup/stream terpotong dipetakan `ErrWorkerUnavailable`→502) dan `cmd/gateway -worker` menyajikannya untuk model GGUF yang sama. Test multi-proses (`src/gateway/multiprocess_test.go`): test binary di-re-exec sebagai proses worker sungguhan; gateway (Router+HTTPWorkerExecutor) melayani chat dan stream lintas OS process di loopback, worker dibunuh (node loss) → request berikut 502 bounded dan `/healthz` tetap 200, lalu proses worker pengganti + objek gateway/router baru (restart setara-objek) melayani lagi. Kegagalan lain yang sudah terbukti di suite sebelumnya: slow worker/antrean jenuh (gate deterministik T17.3), corrupt response (unit worker baru), gateway restart setara-objek di atas; partisi jaringan setara node-loss pada loopback (kill koneksi), bukan partisi antar-host. Harness multi-host opt-in `TestMultihostWorkerOptIn` ada dan **di-skip tanpa `GOTORCH_GATEWAY_WORKER_URL`** di environment ini — tidak ada bukti host terpisah, dan runbook di halaman usage `gateway` (keempat bahasa) menyatakan langkah host-terpisah (cmd/gateway -worker + TLS/mTLS + env) sekaligus melarang klaim multi-host dari hasil loopback. Runbook operasional (startup checks, metrik yang dibaca, shutdown/drain, node loss, saturasi antrean, multi-host opt-in) ditulis di halaman usage `gateway`; validasi konfigurasi dilakukan constructor (`Config.Validate`, `RouterConfig.Validate`, descriptor) dan guard plaintext cmd. Dibuktikan test worker/metrics/multiprocess di atas suite T17.1–T17.5; race `CC=gcc`, vet, cross-build, validator docs lulus. Batas jujur: P21-008 **tetap belum dicentang** karena harness multi-host belum pernah lulus di host terpisah; klaim topologi yang terbukti hanya local-only dan multi-process loopback.

### T17.7 — Multi-host verification and completion gate

> Subtask ini tidak ada di rencana awal TASK_17 (T17.0–T17.6 adalah breakdown aslinya); definisi ini ditambahkan 2026-12-07 karena pekerjaan yang tersisa untuk menutup TASK_17 persis adalah gerbang verifikasi yang oleh guardrail TASK_17/T17.6 sengaja tidak diklaim dari bukti loopback.

- [ ] Execute the opt-in multi-machine harness on two separate hosts with mTLS and a reproducible model fixture; record per-operation evidence (chat, stream, embeddings, node loss on the remote host) with host/OS/Go versions before claiming multi-host support.
- [x] Strengthen the opt-in harness (chat + stream + embeddings, explicit platform/token configuration, bounded timeouts, skip-by-default with instructions).
- [x] Prove mTLS transport across separate OS processes (labeled loopback evidence, not multi-host evidence).
- [x] Provide reproducible verification scripts and a two-host runbook with an evidence checklist.
- [x] Publish the verified topology boundary (what loopback/multi-process evidence proves vs. what remains unproven; P21-008 stays open until the separate-host run passes).

**Acceptance:** P21-008 and the remaining Definition-of-Done item are checked only after a recorded passing separate-host run; until then TASK_17 remains In progress and remote-worker authentication/transport security on a separate host remains unqualified.

**Evidence (2026-12-07, Windows AMD64, satu host):** harness opt-in `TestMultihostWorkerOptIn` diperkuat mencakup chat, stream, dan embeddings dengan timeout terbatas dan konfigurasi platform/token eksplisit via env, tetap skip-by-default dengan instruksi; transport mTLS antar-proses dibuktikan baru (`TestMultiprocessMTLSWorkerProcess`: proses worker anak menyajikan TLS wajib sertifikat klien, HTTPClient polos gagal handshake, gateway dengan `ClientTLSConfig` mTLS melayani chat+stream lintas proses) — bukti ini berlabel loopback/multi-process, bukan multi-host. Skrip reproduksibel `.github/scripts/gateway-multihost-verify.ps1` dan `.sh` menjalankan harness yang sama terhadap URL worker yang diberikan dan mendokumentasikan langkah node-loss manual + pencatatan bukti; runbook halaman usage `gateway` diperbarui menunjuk skrip itu. Environment eksekusi saat ini terbukti tidak memiliki host kedua (tidak ada docker, satu antarmuka jaringan fisik), sehingga item eksekusi host-terpisah **sengaja tetap belum dicentang** dan P21-008/DoD autentikasi tetap terbuka — tidak ada klaim multi-host yang dibuat dari bukti loopback mana pun di subtask ini.

**Pembaruan evidence (2026-12-09, Windows host + guest WSL2):** bukti baru yang lebih kuat dari loopback satu-OS kini tercatat di `docs/internal/audit/P21_VERIFICATION.md` — router yang berjalan di guest Ubuntu WSL2 (kernel/OS terpisah) menjalankan harness opt-in yang sama melawan proses worker Windows: chat, stream, dan embeddings lulus; worker Windows dimatikan membuat harness guest gagal `connection refused` (node loss), dan worker yang dinyalakan ulang memulihkan layanan (PASS lagi). Upaya arah sebaliknya (Windows → IP guest NAT) timeout karena jaringan WSL sesi ini, dan itu dicatat sebagai temuan lingkungan, bukan bug gateway. Klasifikasi tetap: guest WSL2 berbagi mesin fisik dan (pada konfigurasi yang berhasil) namespace loopback termirror dengan host, jadi ini bukti lintas-OS, **bukan** bukti dua mesin fisik terpisah. Item eksekusi T17.7 dan P21-008 tetap belum dicentang; batas terpublikasi di halaman usage gateway diperbarui keempat bahasa dengan klasifikasi ini.

**Pembaruan evidence (2026-12-10, TASK_31 readiness):** persiapan kualifikasi separate-host dicatat di `TASK_31_AUDIT_T31.1.md` (environment), `TASK_31_AUDIT_T31.2.md` (keamanan transport/otorisasi termasuk expiry dan rotasi trust), `TASK_31_AUDIT_T31.3.md` (routing capability/revision, cancel tengah stream, negatif mismatch pada harness opt-in), dan `TASK_31_AUDIT_T31.6.md` (protokol trial berulang). Semua berlabel loopback/rehearsal; item eksekusi host-terpisah T17.7 dan P21-008 tetap belum dicentang.

## 5. Dependencies and downstream mapping

P21 maps to TASK_17. It consumes model/session APIs from TASK_14, memory admission from TASK_15, orchestration/RAG APIs from TASK_16 and worker/transport foundations from P10. TASK_17 provides the serving plane; it does not replace distributed training or the existing collective engine.

## 6. Definition of Done

- [x] A documented Go-native HTTP gateway serves explicitly supported model tasks.
- [x] Local serving works without remote workers or hosted control-plane services.
- [x] Request routing, queues, streaming, cancellation and resource budgets are bounded.
- [ ] Authentication and transport security are verified for clients and remote workers.
- [x] Multi-process and multi-machine evidence are reported separately.
- [x] Operational metrics and failure runbooks reflect actual implementation.

> Item DoD ke-4 sengaja tetap belum dicentang: autentikasi dan TLS/mTLS terverifikasi pada level unit/loopback (termasuk handshake mTLS nyata), tetapi belum pada deployment multi-host terpisah. Lihat evidence T17.5/T17.6 dan P21-008 yang tetap terbuka.

**Guardrail:** a gateway that forwards requests to one local process is not a distributed inference system. Multi-node claims require separate-host evidence.
