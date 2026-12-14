# TASK 47 — Audit T47.0: Pemetaan Implementasi TASK_21 ke Permukaan MCP

Tanggal audit: 2026-12-14.
Dokumen ini adalah audit T47.0 untuk TASK_47. Ia bukan klaim implementasi: tidak ada perubahan kode oleh dokumen ini, dan tidak ada alat observabilitas MCP yang tersedia oleh dokumen ini.

> **Status snapshot:** audit ini memotret keadaan **sebelum** T47.1. Keputusan per alat di §4 dan §8 mengikat pekerjaan T47.1–T47.5. Status kanonik tetap di `docs/internal/planning/TASK_47.md`.

## 1. Ruang lingkup dan metode

Audit mencakup implementasi sumber TASK_21 dan batas MCP yang sudah ada (TASK_45/TASK_46):

| Berkas/Paket | Peran |
| --- | --- |
| `src/observability/health.go`, `health_part2.go` | `HealthSnapshot`, `PublicHealth`, `CollectHealth`, `CollectMappings`, `CollectFileDescriptors` |
| `src/observability/metrics.go` | `MetricDefinition`, `DefaultDefinitions` (22 metrik), skema label tertutup, reservasi nama label |
| `src/observability/registry.go`, `snapshot.go` | `Registry` (Inc/Add/SetGauge/Observe), `Snapshot()` deterministik, `Definitions()`, `Stats()` |
| `src/observability/slo.go`, `slo_part2.go` | `SLODefinition`, `EvaluateSLO`/`EvaluateSLOs`, `ReferenceSLOs`, state `insufficient_data` |
| `src/observability/memory.go`, `sampler.go`, `profile.go` | `CollectMemoryProfile` (provenans measured/estimated/unavailable), `CaptureProfile` |
| `src/observability/event.go`, `log.go`, `sink.go`, `async.go`, `redact.go` | `Event`, `LogRecord`, `Logger`, sink, `RedactRecord`/`LooksSensitive` |
| `src/observability/span.go`, `timing.go`, `correlation.go` | `SpanRecord`, `MemoryRecorder`, `Tracer`, `SummarizeSpans`, `Correlation`, `NewCorrelationID` |
| `src/gateway/health.go`, `http_part2.go` | Preceden produksi: `healthSnapshot()` dari `CollectHealth`, diagnostik terautentikasi, evaluasi SLO dari input health+memory |
| `src/inference/model_runtime.go` | `ModelRuntime.Stats()`/`Snapshot()`/`Capabilities()`/`State()` sebagai sumber timing agregat per alias |
| `cmd/gotorch-mcp/main.go` | Wiring proses: hanya `auditLogger` (`JSONSink` ke stderr) untuk alat runtime TASK_46 |
| `cmd/gotorch-mcp/server.go`, `runtime_tools.go` | Dispatch `tools/call`, `toolDefinitions()` (modern-only), `runtimeAllowed`, batas output 64 KiB |
| `cmd/gotorch-mcp/runtime_auth.go` | Principal terverifikasi `RuntimeCaller` dari context (snapshot token startup, trusted header operator, env stdio operator) |
| `cmd/gotorch-mcp/runtime_policy.go`, `runtime_policy_validate.go` | `RuntimePolicy.ToolAllowed` default-deny, `knownTools` tertutup, `RetentionConfig` (TTL + `MaxRetainedResults`) |
| `cmd/gotorch-mcp/runtime_audit.go` | Satu `LogRecord` TASK_21 teredaksi per panggilan runtime, stage `tool.execute`, fields `tool/principal/decision/reason/alias`, `DurationMS`, `tokens_generated` |
| `cmd/gotorch-mcp/runtime_inference.go`, `runtime_inference_backend.go` | Inferensi sinkron tanpa run registry; `boundedInferenceResult{alias, model_name, revision, backend, tokens_generated, duration_ms, finish_reason}` |

Baseline test dijalankan ulang pada audit ini: `go test ./cmd/gotorch-mcp ./src/observability ./src/gateway ./src/inference -count=1` → **PASS** (keempat paket). Pencarian literal kelima nama alat yang diusulkan di `cmd/gotorch-mcp`, `src/`, dan `docs/internal/planning/TASK_47.md` hanya menemukan baris usulan di TASK_47 §4 — tidak ada implementasi.

## 2. Inventaris kontrak TASK_21 yang dapat dipakai ulang

### 2.1 Health/readiness — ADA, siap pakai

- `CollectHealth(HealthInputs)` membangun snapshot tervalidasi: sumbu liveness/readiness terpisah, state turunan `healthy|degraded|draining|not_ready|dead|unknown`, kode `HealthReason` stabil, antrean terurut dan terpotong ke `MaxHealthQueues=32` dengan `TruncatedQueues`, saturasi dinilai sebelum pemotongan.
- Kolektor mengisi sendiri yang terukur proses: goroutine (`runtime.NumGoroutine`), file descriptor (`CollectFileDescriptors`; Linux `/proc/self/fd`, platform lain `Available=false` eksplisit, bukan tebakan), mapping storage proses (`CollectMappings` dari `storage.Stats()`).
- `HealthSnapshot.Validate()` menolak snapshot tak konsisten; `Public()` adalah proyeksi minimal untuk pemanggil tak terautentikasi.
- Preceden: gateway membangun snapshot yang sama persis dari state router/direktori (`src/gateway/health.go:healthSnapshot`) dan mengekspos ringkasan terproyeksi pada diagnostics terautentikasi (`diagnostics.read`).

### 2.2 Metrik — kontrak ADA, data di proses MCP TIDAK ADA

- `Registry` adalah registry in-process berbatas (default 1024 series/256 definisi, batas keras terpisah), label wajib persis skema tertutup definisi; nama label terlarang untuk korelasi/payload (`isReservedLabelName`) sehingga kardinalitas tinggi tidak dapat masuk lewat definisi.
- `DefaultDefinitions()` mendefinisikan 22 metrik `gotorch_*` bertipe counter/gauge/histogram dengan unit dan bucket eksplisit.
- `Snapshot()` adalah salinan dalam terurut deterministik (nama lalu kode label). **Snapshot tidak membawa timestamp** (`snapshot.go`): tidak ada jendela waktu bergulir; nilai adalah kumulatif sejak registry dibuat. Gauge adalah titik-waktu saat snapshot.
- **Kenyataan proses MCP saat ini:** `cmd/gotorch-mcp` tidak membuat `observability.Registry` sama sekali, tidak memanggil `RegisterDefaults`, dan tidak mencatat metrik apa pun. Jalur audit hanya memancarkan `LogRecord` ke stderr; jalur inferensi tidak memanggil `Inc`/`Observe`. Mengambil snapshot hari ini menghasilkan nol series untuk semua metrik.

### 2.3 SLO — evaluator ADA, konfigurasi deployment di MCP TIDAK ADA

- `EvaluateSLO`/`EvaluateSLOs` mengevaluasi definisi terhadap `SLOInputs{Metrics, Health, Memory}`; sumber yang absen menghasilkan `insufficient_data` dengan `Value` nil — evaluator tidak pernah menyimpulkan sehat dari ketiadaan data. `latency_p95_bucket` adalah estimasi resolusi bucket (bukan interpolasi); kasus overflow +Inf ditandai `ExceedsScale` dengan state `breached`.
- `ReferenceSLOs()` adalah katalog **contoh** TASK_21 (ambang 0.01 error rate, 2 GiB resident, dst.) yang didokumentasikan sebagai titik awal deployment, bukan SLO terdeklarasi suatu deployment.
- Preceden: gateway mengevaluasi `cfg.SLODefinitions` milik operator pada diagnostics, dengan input health+memory saja (metrik kosong → SLO berbasis metrik berstatus `insufficient_data` secara jujur). `RuntimeToolsConfig` MCP saat ini tidak memiliki field definisi SLO.

### 2.4 Memori dan profil — pengukuran titik-waktu ADA, paparan mentah TIDAK untuk MCP

- `CollectMemoryProfile(MemoryInputs{})` mengukur heap Go, RSS proses (Linux/Windows), mapped virtual storage, dan ukuran virtual per platform; komponen yang tidak tersedia dinyatakan `unavailable` dengan byte 0 secara eksplisit. KV-cache/workspace hanya terisi dari pemilik (`MemoryInputs`), yang tidak dimiliki adapter MCP.
- Setiap pengumpulan memanggil `runtime.ReadMemStats` (kode pengungkapan `MemoryCollectionOverhead`), sehingga metrik ini bukan gratis per panggilan.
- `CaptureProfile` (CPU/heap/goroutine) adalah operasi mahal opt-in. Ia **tidak** termasuk permukaan TASK_47 (guardrail: tidak ada aktivasi profil, §8).

### 2.5 Span, timing, dan run — TIDAK TERCATAT di proses MCP

- `Tracer`/`SpanRecorder`/`MemoryRecorder` (ring berbatas, drop-oldest, `Stats`) dan `SummarizeSpans` (basis `span_timestamps`: load, TTFT, inter-token dari timestamp span) tersedia sebagai kontrak.
- **Kenyataan proses MCP saat ini:** adapter GGUF (`runtime_inference_backend.go:newGenerator`) membuat generator tanpa opsi `Tracer`, dan jalur MCP tidak memasang `MemoryRecorder`. Tidak ada span inferensi yang tercatat di proses MCP. Timing inferensi yang benar-benar ada hanya pada hasil panggilan sinkron (`boundedInferenceResult.duration_ms`, `tokens_generated`, backend aktual) dan agregat `ModelRuntime.Stats()` per alias (`Submitted/Completed/Failed/Rejected/InFlight/Queued/RunNS/...`).
- TASK_46 memutuskan inferensi **sinkron tanpa run registry**: tidak ada run ID, tidak ada retensi hasil, dan hasil hanya kembali kepada pemanggilnya. Karena itu tidak ada sumber existing untuk lookup run per ID.

### 2.6 Log dan redaksi — emisi audit ADA, retensi kueri TIDAK ADA

- `Logger.Log` selalu meredaksi (`RedactRecord`) sebelum sink: teks error diganti kategori tertutup, fields sensitif (prompt/completion/output/token/secret/dst.) diganti `[REDACTED]`, path direduksi ke basename yang diperiksa, URL kehilangan query/fragment, tipe non-skalar diredaksi, string panjang/kontrol/terlihat-kredensial diredaksi.
- Audit TASK_46 (`runtime_audit.go`) hanya memancarkan metadata terbatasi ke `JSONSink` di stderr. Tidak ada penyimpanan in-process yang dapat dikueri ulang, dan urutan panggilan observabilitas sendiri tidak dirancang untuk dibaca kembali.
- `correlation` audit hanya terisi `ModelID`/`ModelRevision` untuk alias allowlist yang dikenal. Tidak ada `TenantID`, `WorkerID`, `SessionID`, atau trace context yang ditetapkan adapter MCP.

## 3. Klasifikasi data dan semantik jendela

| Kelas | Sumber MCP yang relevan | Perlakuan di respons |
| --- | --- | --- |
| Terukur (measured) | `CollectHealth`: goroutine, FD (platform tersedia), mapping, antrean yang dipasok pemilik; series registry yang benar-benar tercatat; komponen memori dengan provenans `measured` | Nilai apa adanya + `collected_at` |
| Kumulatif sejak start | Semua counter/histogram registry; agregat `ModelRuntime.Stats()` | `basis: cumulative_since_process_start`; bukan jendela bergulir, bukan laju |
| Estimasi resolusi bucket | SLO `latency_p95_bucket` | Nilai = batas atas bucket; overflow ditandai `exceeds_scale`, bukan angka karangan |
| Estimasi pemilik | Estimasi workspace per-run TASK_46 (`estimateWorkspaceBytes`) | **Tidak diekspos** oleh TASK_47 (internal admission, bukan pengukuran) |
| Tidak tersedia (explicit unavailable) | FD di non-Linux; memori KV/workspace di proses MCP; metrik allowlist tanpa series; run/event di luar retensi; SLO tanpa input cukup | `available=false` / `insufficient_data`; tidak pernah angka 0 sebagai pengganti ketiadaan |
| Konfigurasi deployment | Definisi SLO operator; ambang objektif; jendela SLO (`WindowSeconds` adalah jendela ambisi konfigurasi, evaluator menilai snapshot kumulatif apa adanya) | Dilabeli konfigurasi, bukan jaminan universal |

Zero yang terukur (series ada dengan nilai 0, antrean terukur kedalaman 0) tetap dapat dibedakan dari unavailable karena ketersediaan dinyatakan eksplisit per metrik/evaluasi. Bidang `HealthSnapshot` tanpa dimensi di proses MCP (`Workers`, `Sessions`, `CacheBytes/Capacity`) **tidak** diproyeksikan pada §4.1 — angka nol di sana berarti "tidak dinyatakan pemilik", bukan pengukuran nol.

## 4. Pemetaan alat yang diusulkan ke existing API

Nama dan skema final di bawah mengikuti tabel TASK_47 §4. Iklan alat tetap hanya pada jalur modern `tools/list` (`Server.toolDefinitions()`); jalur legacy tetap membekukan lima alat dokumentasi, seperti alat runtime TASK_46.

| Alat | Existing API | Keputusan T47.0 | Syarat sebelum implementasi |
| --- | --- | --- | --- |
| `get_runtime_health` | `observability.CollectHealth` + `HealthSnapshot.Validate` | **Dukung (T47.1)** — tanpa subsystem baru | Masukan proprietary di bawah; proyeksi allowlist; cache FD singkat mengikuti preceden gateway bila FD dibaca per panggilan |
| `get_runtime_metrics` | `observability.Registry.Snapshot`/`Definitions()` atas `DefaultDefinitions()` | **Bersyarat (T47.1)** — permukaan kueri saja akan selalu unavailable | Wiring registry ke proses MCP **dan** pencatatan metrik pada call site existing (§4.2); tanpa keduanya alat tidak diimplementasikan |
| `get_inference_run_summary` | **Tidak ada** — tidak ada run registry/ID/retensi (keputusan sinkron TASK_46) | **Bersyarat (T47.2)** dengan desain §5 | Store metadata-only caller-scoped; reuse `RetentionConfig`; tanpa store, alat dihapus dari cakupan seperti `get_inference_result` pada T46.0 |
| `list_runtime_events` | `observability.LogRecord` audit TASK_46 yang sudah teredaksi | **Bersyarat (T47.2)** — hanya event audit MCP, bukan log runtime umum | Retensi ring berbatas dari record yang sudah diredaksi; filter principal; proyeksi allowlist; nama alat tidak boleh mengklaim cakupan di luar itu pada dokumentasi |
| `get_slo_summary` | `observability.EvaluateSLOs` atas `ReferenceSLOs` yang dikonfigurasi operator | **Bersyarat (T47.3)** — hanya SLO terdeklarasi deployment | Field konfigurasi SLO baru tervalidasi startup; `ReferenceSLOs` tidak diekspos sebagai SLO deployment (§4.5) |

### 4.1 `get_runtime_health`

Masukan `HealthInputs` dari state MCP yang benar-benar dimiliki adapter:

| Field | Nilai MCP | Alasan |
| --- | --- | --- |
| `Ready` | ≥1 alias terikat berstatus `Ready` (`BoundedInferenceModels`) | Mengikuti semantik gateway (`len(models) > 0` terdaftar); proses inspection-only tanpa model termuat adalah `not_ready` untuk permukaan inferensi, bukan sehat |
| `Draining` | `false` selama proses hidup | Tidak ada state draining pada Server; penutupan `BoundedInferenceModels` membuat alias tidak `Ready`, bukan draining |
| `Queues` | Satu antrean pemilik bernama `inference`, kedalaman = jumlahan `InFlight+Queued` agregat `ModelRuntime.Stats()` per alias, kapasitas `0` (= tak diketahui) | Terukur di titik koleksi; saturasi tidak disimpulkan dari kapasitas 0. Memerlukan accessor agregat kecil pada `BoundedInferenceModels` (penerusan `Snapshot()`, bukan subsystem baru) |
| `Workers`, `Sessions`, `CacheBytes/Capacity` | Tidak dipasok | Proses MCP tidak memiliki worker registry, sesi, atau akuntansi cache; tidak dikarang |
| Goroutine/FD/Mapping | Diisi `CollectHealth` | Terukur proses; FD mengikuti ketersediaan platform |

Proyeksi respons (allowlist): `collected_at`, `liveness`, `readiness`, `state`, `reason`, `degraded`, `draining`, `goroutines`, `file_descriptors{available,count}`, `mappings{open_mappings,mapped_bytes,outstanding_handles}`, `queues[]`, `truncated_queues`. `Workers`/`Sessions`/`CacheBytes`/`CacheCapacity` sengaja **tidak** diproyeksikan (§3). Kegagalan `Validate`/koleksi menghasilkan result error eksplisit "observability unavailable", bukan snapshot parsial. Berbeda sumber dari `runtime_status` TASK_46 (ringkasan policy/inspeksi) — dokumentasi T47.5 wajib menyatakan keduanya tidak saling menggantikan.

### 4.2 `get_runtime_metrics`

Allowlist compile-time adalah subset `DefaultDefinitions()` yang call site MCP existing benar-benar dapat mencatat tanpa instrumentasi baru di paket `src/`:

| Metrik | Kind/Unit | Call site existing | Semantik |
| --- | --- | --- | --- |
| `gotorch_tool_calls_total` | counter / calls | `auditedRuntimeCall` (`outcome` dari klasifikasi audit existing: success/error/cancelled/denied) | Kumulatif sejak start termasuk panggilan observabilitas itu sendiri |
| `gotorch_tool_duration_seconds` | histogram / seconds | `auditedRuntimeCall` (durasi wall panggilan) | Bucket latensi standar definisi; respons membawa `count`/`sum`/`bucket_counts` mentah, tanpa p95 karangan |
| `gotorch_generation_tokens_total` | counter / tokens | Sukses `callRunBoundedInference` (`kind=decode`, hanya bila `tokens_generated > 0`) | Token ter-generate terukur adapter; `kind=prefill` tidak pernah dicatat (adapter tidak mengembalikan hitungan prefill — tidak diestimasi) |

Metrik `DefaultDefinitions()` lain (gateway, worker RPC, retrieval, workflow, load, queue, cache, memory) **tidak** diiklankan oleh permukaan MCP: label tertutupnya (`queue=gateway|session|workflow`, `operation=chat|embeddings`, dst.) tidak sesuai proses MCP dan memaksakannya akan mengarang arti. Kegagalan exporter/metrik yang tercatat tidak boleh mengubah hasil panggilan alat (pencatatan best-effort di lapisan adapter, mengikuti `Logger` yang tidak pernah gagal).

Bentuk alat: tanpa argumen pada tranche pertama (ringkasan seluruh allowlist, terurut nama deterministik), skema ketat `additionalProperties: false`. Per metrik: `name`, `kind`, `unit`, `description` (dari `Definitions()`), `available`, `basis`, dan `series[]` (labels + `value` untuk counter/gauge, atau `count`/`sum`/`bucket_bounds`/`bucket_counts` untuk histogram). Diperlukan `collected_at` dan `basis: cumulative_since_process_start` di envelope karena `Snapshot` sendiri tidak membawa waktu. `available=false` berarti definisi ada tetapi tidak ada series tercatat — bukan nol. Kegagalan batas respons tetap mengikuti `runtimeJSONResult` (tolak utuh di atas 64 KiB, tidak potong senyap).

Tidak ada argumen label, nama metrik bebas, atau ekspresi kueri dalam bentuk apa pun (guardrail #4). Registry yang di-wire di server memakai `RegisterDefaults()` dengan batas default `Registry` (1024 series) — kartu kardinalitas tetap ditanggung kontrak TASK_21, bukan lapisan MCP baru.

### 4.3 `get_inference_run_summary`

Sumbernya adalah desain sempit pada §5, bukan API existing. Ringkasan hanya memuat metadata yang sudah dihasilkan adapter pada panggilan sinkron: alias allowlist, `model_name`, `revision`, backend aktual dari `CapabilitySnapshot`, `started_at`, `duration_ms`, `tokens_generated`, `max_output_tokens`, `finish_reason`, dan kategori error TASK_21 untuk kegagalan. Prompt, output teks, dan isi lain **tidak pernah** disimpan di store maupun dikembalikan — berbeda dengan `boundedInferenceResult` sinkron yang memang mengembalikan output kepada pemanggilnya sendiri.

### 4.4 `list_runtime_events`

Data yang dapat dibaca hari ini hanyalah record audit TASK_46 itu sendiri (stage `tool.execute`, component `gotorch-mcp-runtime`). Karena itu permukaan ini di T47.2 didefinisikan secara eksplisit sebagai **event audit alat runtime MCP milik pemanggil**, bukan penjelajah log runtime umum:

- Retensi: sink tee di `cmd/gotorch-mcp` menerima record yang sudah diredaksi `Logger` (redaksi sebelum simpan) lalu meneruskannya ke `JSONSink` stderr seperti hari ini **dan** ke ring in-process berbatas. Ring baru adalah retensi adapter, bukan sistem telemetri kedua: preceden bentuknya `MemoryRecorder` TASK_21 (ring, drop-oldest, stats), tetapi implementasinya untuk `LogRecord` hidup di `cmd/gotorch-mcp` karena paket observability memang tidak menyediakan penyimpanan log.
- Scoping: hanya record dengan `Fields["principal"]` sama dengan principal terverifikasi pemanggil. Record tanpa principal (percobaan tak terautentikasi) tidak terlihat oleh siapa pun lewat alat ini.
- Proyeksi (allowlist): `time`, `level`, `message`, `stage`, `phase`, `error_category`, `duration_ms`, dan `fields` terbatas `{tool, decision, reason, alias, tokens_generated}`. `principal` tidak diproyeksikan (konstan = pemanggil), `correlation`/`trace` tidak diproyeksikan (audit MCP tidak menetapkan trace; korelasi model sudah terwakili `alias`).
- Paginasi: `limit` (default 20, maksimum 50) + `offset` (maksimum 256) atas salinan snapshot ring yang konsisten terurut terbaru→terlama. Tidak ada filter teks, filter field, atau ekspresi pemanggil.
- Batas retensi diturunkan dari `RetentionConfig` yang sudah ada dengan cap keras adapter (usulan: `min(MaxRetainedResults, 1024)`, eviksi drop-oldest, TTL tidak berlaku pada ring audit — dinyatakan pada dokumentasi, bukan disembunyikan).

### 4.5 `get_slo_summary`

- Definisi yang dievaluasi hanya yang dikonfigurasi operator. Usulan konfigurasi: field baru `slo_definitions` pada `RuntimeToolsConfig` (JSON), divalidasi startup dengan batas jumlah (usulan maksimum 16), `SLODefinition.Validate()`, dan nama unik. `ReferenceSLOs()` **tidak** diekspos otomatis: ambangnya contoh TASK_21, dan TASK_47 melarang menciptakan ambang universal baru — operator yang menginginkannya menyalin definisi itu ke konfigurasi deployment secara eksplisit, barulah ia menjadi SLO terdeklarasi.
- Input evaluasi: `Metrics` = snapshot registry MCP (§4.2, hanya metrik tercatat yang ada), `Health` = builder §4.1 yang sama, `Memory` = `CollectMemoryProfile` **hanya bila** ada definisi `memory_budget` yang dikonfigurasi (menghindari biaya `ReadMemStats` pada panggilan tanpa kebutuhan; komponen KV/workspace akan `unavailable` dan evaluasi memory tetap jujur).
- Per hasil: `name`, `kind`, `objective`, `unit`, `window_seconds` (dari definisi, dilabeli jendela konfigurasi — evaluator menilai snapshot kumulatif apa adanya), `state` (`met|breached|insufficient_data`), `value` (dihilangkan saat insufficient/overflow), `exceeds_scale` bila relevan, `source` turunan kind (`metrics|health|memory`), `collected_at`.
- Apabila tidak ada SLO yang dikonfigurasi: result sukses eksplisit dengan daftar kosong + `available=false` alasan "no SLOs declared by operator" — bukan `healthy`.
- Preceden gateway (`handleDiagnostics`) mengonfirmasi bentuk ini: evaluasi atas definisi konfigurasi server, bukan katalog contoh bawaan.

## 5. Desain run store sempit untuk `get_inference_run_summary` (T47.2)

Desain ini sengaja lebih kecil dari job scheduler umum apa pun (non-goal TASK_46 §49 tetap berlaku):

- **Penciptaan**: satu record dibuat di `callRunBoundedInference` **setelah** admission lolos dan backend dipanggil (sukses, gagal, timeout, cancelled, panic backend). Penolakan pre-run (authz, alias, validasi, admission) bukan run dan tidak menciptakan record — ia sudah tercatat sebagai event audit.
- **Isi record** (metadata saja): `run_id`, `principal` (internal, tidak diproyeksikan), `alias`, `model_name`, `revision`, `backend`, `started_at`, `duration_ms`, `tokens_generated` (+ penanda ada/tidak), `max_output_tokens`, `finish_reason`, `error_category` (dihilangkan saat sukses). Tidak ada prompt, output, path, atau teks error mentah; kategori mengikuti taksonomi tertutup TASK_21 (`ClassifyRuntimeAudit` existing sebagai preceden pemetaan).
- **Identitas**: `run_id` dari `observability.NewCorrelationID()` (128-bit hex, non-nol) — format yang sama dengan korelasi TASK_21; validasi lookup meniru ketatnya (32 hex kecil, bukan nol). ID dikembalikan hanya kepada pemanggil yang menjalankan run, pada respons sinkron existing (penambahan field `run_id` opsional pada `boundedInferenceResult` adalah keputusan skema T47.2 yang wajib didokumentasikan sebagai perubahan aditif).
- **Retensi**: map + urutan insert di belakang mutex pada Server; kapasitas = `Retention.MaxRetainedResults` yang di-clamp keras adapter ke `[1, 1024]`; TTL = `Retention.TTL` existing dengan sweep malas saat insert dan lookup. Restart proses menghilangkan seluruh store — keterbatasan ini dinyatakan, bukan disimpan diam-diam ke disk (tidak ada persistensi yang diotorisasi TASK_47).
- **Akses**: lookup mensyaratkan principal pemanggil sama dengan pemilik record. Run tidak dikenal, sudah kedaluwarsa, dan milik principal lain menghasilkan pesan generik identik (mengikuti pola `runtimeToolDeniedMessage` tanpa oracle). Lookup tidak memperpanjang TTL (bukan mekanisme keep-alive).
- **Ownership**: store tidak memegang tensor, model, atau handle apa pun — hanya skalar dan string terbatasi yang sudah diproyeksikan untuk respons. Tidak ada kelas kepemilikan tensor yang terlibat pada TASK_47.

## 6. Allowlist ekspos dan daftar non-ekspos

### 6.1 Boleh diekspos (setelah T47.1–T47.3, dengan gate masing-masing)

- Status health TASK_21 terproyeksi (§4.1) dan ringkasan ketersediaan metrik terdefinisi (§4.2).
- Metadata run milik pemanggil sendiri (§5) dan event audit milik pemanggil sendiri terproyeksi (§4.4).
- Hasil evaluasi SLO terdeklarasi operator beserta objektif dan jendelanya (§4.5).
- Nama metrik allowlist, kind, unit, deskripsi statis definisi, dan label series dari himpunan tertutup definisi (bukan nilai dari pemanggil).

### 6.2 Tidak pernah diekspos

| Kategori | Contoh konkret | Dasar |
| --- | --- | --- |
| Konten payload | prompt, completion/output model, isi dokumen, argumen tool selain metadata audit | TASK_47 guardrail #3; kontrak `LogRecord`/`Event` TASK_21 memang tanpa field teks bebas |
| Kredensial dan identitas mentah | token principal, nilai `TokenEnv`, header, cookie, env mentah/hostname | Principal hanya membatasi akses; tidak pernah menjadi isi respons |
| Identitas korelasi lintas principal | `tenant_id`, `session_id`, `request_id`, `worker_id` milik orang lain; `trace_id`/`span_id` sebagai argumen lookup | Tidak ada alat trace lookup; scope hanya milik pemanggil (§5, §4.4) |
| Path dan koordinat mesin | path registry/artefak/model, direktori katalog, path berkas konfigurasi | Sama dengan larangan TASK_46 pada permukaan inspeksi |
| Mutasi dan kontrol | reset metrik, ubah SLO/exporter/policy, aktifkan profil (`CaptureProfile`), kueri mentah (PromQL/filter log bebas) | TASK_47 guardrail #2, #4; §8 |
| Estimasi sebagai pengukuran | `kind=prefill` hasil karangan, workspace estimate, p95 interpolasi, RSS dari mapped bytes | §3: provenans wajib dipertahankan |
| Detail worker/tenant di luar scope | inventaris worker per item, daftar principal lain | `HealthSnapshot` sendiri hanya membawa hitungan; proyeksi §4.1 bahkan membuang dimensi kosong MCP |

## 7. Model akses dan propagasi identitas

- **Reuse penuh TASK_46**: principal terverifikasi dari transport (`runtime_auth.go`) masuk context sebagai `RuntimeCaller`; setiap alat memeriksa `runtimeAllowed(ctx, tool)` (policy enabled + authenticated + `RuntimePolicy.ToolAllowed`) per panggilan. Default deny tidak berubah.
- `runtime_policy_validate.go:knownTools` adalah daftar tertutup nama alat yang boleh dikonfigurasi operator. Kelima nama T47 wajib ditambahkan di T47.1 bersama validasi konfigurasi SLO — sampai saat itu operator tidak dapat mengaktifkannya, yang merupakan perilaku fail-closed yang benar.
- Perbedaan dari model akses TASK_21 di gateway: gateway memakai scope (`diagnostics.read`, `diagnostics.profile`) pada servernya sendiri; proses MCP **tidak** memiliki sistem scope. Padanan MCP adalah role per-alat pada `ToolPolicy` existing. Audit ini tidak mengusulkan sistem role kedua: operator menetapkan role (mis. role monitor khusus) per alat observabilitas lewat konfigurasi existing, dan dokumentasi T47.5 menyatakan matriksnya.
- Scope isi berbeda per alat: health/metrics/SLO adalah sinyal agregat proses (otorisasi murni per role; tidak ada dimensi principal pada label metrik TASK_21, dan itu disengaja), sedangkan run summary/event audit terfilter principal pemanggil.
- Stdio: tanpa `GOTORCH_MCP_STDIO_CALLER` operator, tidak ada principal dan semua alat observabilitas denied — sama persis dengan alat runtime.
- Audit: kelima alat dibungkus `auditedRuntimeCall` existing pada dispatch `server.go`; panggilan observabilitas sendiri ikut teraudit (dan, setelah T47.1, ikut tercatat pada `gotorch_tool_calls_total`) — dinyatakan sebagai basis pengukuran agar tidak disalahbaca sebagai lalu lintas inferensi.

## 8. Keputusan no-go

1. **Tidak ada subsystem telemetri kedua.** Tidak ada library metrik/tracing/log baru, exporter, dashboard, atau database monitoring (guardrail #9). Yang diizinkan hanya wiring kontrak TASK_21 existing ke proses MCP (registry, ring retensi adapter, store §5) — ketiganya dinyatakan sebagai keputusan implementasi per tranche, bukan diam-diam.
2. **Tidak ada penjelajah trace/log mentah dan tidak ada lookup trace ID.** `SummarizeSpans` tersedia tetapi tidak diekspos pada tranche TASK_47 mana pun tanpa review privasi terpisah (TASK_47 §4); span tidak dicatat di proses MCP (§2.5), jadi tidak ada yang bisa dikueri secara jujur hari ini.
3. **Tidak ada profil.** `CaptureProfile` tetap tanpa permukaan MCP.
4. **Tidak ada mutasi.** Tidak ada reset counter, perubahan SLO/policy/exporter, atau gerbang yang dapat mengubah perilaku runtime dari alat observabilitas.
5. **`ReferenceSLOs` tidak menjadi SLO deployment otomatis** (§4.5) dan tidak ada ambang universal baru.
6. **Run summary tanpa store §5 tidak diimplementasikan.** Jika desain §5 tidak disetujui maintainer, alat dihapus dari cakupan T47.2 (pola yang sama dengan penolakan `get_inference_result` di T46.0), bukan diimplementasikan sebagai lookup palsu atas data audit stderr.
7. **Metrik tanpa call site tidak diiklankan** (§4.2). Mengiklankan 22 metrik definisi yang tidak pernah tercatat di proses MCP akan menghasilkan permukaan yang selalu `unavailable` — ditolak sebagai desain.
8. **Tidak ada perubahan metadata versi/rilis** (guardrail #10) dan tidak ada paket core baru.

## 9. Threat model ringkas (untuk T47.4)

| Ancaman | Mitigasi existing/design | Sisa yang wajib dibuktikan T47.4 |
| --- | --- | --- |
| Oracle keberadaan run/event lintas principal | Pemfilteran principal + pesan generik identik (§5, §4.4) | Uji adversarial: ID acak, ID milik principal lain, ID terformat salah — semua identik |
| Bypass allowlist metrik via nama/label/ekspresi | Tidak ada argumen kueri; skema ketat; registry menolak label di luar definisi | Uji nama di luar allowlist, field tak dikenal, payload raksasa |
| Kebocoran canary (prompt/kredensial/path) | Kontrak TASK_21 tanpa teks bebas; audit tidak pernah mencatat payload; proyeksi allowlist §6 | Uji canary pada respons run/event/metrics |
| Biaya kueri menyaingi inferensi | Snapshot registry berbatas 1024 series; memori hanya bila SLO memory terkonfigurasi; batas HTTP TASK_45 existing | Pengukuran overhead §T47.4 (snapshot copy, evaluasi SLO, `ReadMemStats`); cache FD mengikuti gateway bila perlu |
| Event stream tanpa batas | Ring berbatas, `limit`/`offset` maksimum, cap respons 64 KiB existing | Uji di batas dan di atas batas; perilaku drop-oldest dinyatakan |
| Kegagalan telemetri merusak runtime | Pencatatan metrik/retensi best-effort di lapisan adapter; `Logger` tidak pernah gagal | Uji registry/ring gagal tetap mengembalikan hasil inferensi/audit normal |

## 10. Kesimpulan dan urutan implementasi

- `get_runtime_health` adalah satu-satunya alat yang dapat langsung dibangun di atas API existing tanpa wiring data baru; sisanya bersyarat pada wiring yang dinyatakan eksplisit di §4 (registry+pencatatan, retensi audit, store §5, konfigurasi SLO). Ketiganya adalah adopsi kontrak TASK_21 di proses MCP, bukan sistem telemetri baru — tetapi ketiganya tetap perubahan perilaku yang memerlukan tranche dan bukti tersendiri (T47.1–T47.3), bukan satu tranche sekaligus.
- Argumen tandingan yang sengaja dicatat: permukaan yang paling bernilai operator (metrik dan event historis) justru yang datanya **tidak ada** di proses MCP hari ini, dan run store §5 menambah state retensi yang berdekatan dengan audit sinkron TASK_46. Alternatif yang sah adalah mengirim hanya health+SLO atas health/memory (T47.1+T47.3 terbatas) dan menunda metrics/events/run sampai ada kebutuhan operator nyata — audit ini tidak menyembunyikan opsi itu; urutan di bawah tetap menghormatinya karena setiap tranche bersyarat dapat berhenti tanpa membuat tranche sebelumnya tidak jujur.
- Urutan yang diusulkan: T47.1 health (+registry/pencatatan metrik bila disetujui) → T47.2 run/event (bila §5 disetujui) → T47.3 SLO → T47.4 verifikasi (authn/authz, canary, batas, overhead) → T47.5 dokumentasi. Tidak ada tranche yang boleh mengiklankan alat sebelum gate datanya sendiri terpenuhi.

## 11. Verifikasi audit ini

- Pembacaan penuh berkas §1 (sumber non-test observability, gateway health/diagnostics, dan seluruh berkas `runtime_*` MCP non-test yang relevan).
- `go test ./cmd/gotorch-mcp ./src/observability ./src/gateway ./src/inference -count=1` → PASS keempat paket (Windows AMD64 lokal). Race dan platform native lain tetap milik CI kanonis saat push (AGENTS.md §6); audit dokumen ini tidak mengklaimnya.
- Cross-build tidak dijalankan: audit ini tidak mengubah kode.
- Pencarian negatif §1: nol implementasi kelima nama alat; nol pemakaian `observability.Registry`/`MemoryRecorder`/`CollectHealth`/`EvaluateSLO` di kode non-test `cmd/gotorch-mcp`.
- Tidak ada kode yang diubah oleh audit ini.
