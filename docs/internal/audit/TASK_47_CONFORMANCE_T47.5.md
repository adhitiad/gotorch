# TASK 47 — Conformance & Privacy Record T47.5: MCP Observability

Tanggal record: 2026-12-14.
Record ini adalah bukti konformansi/privasi final untuk TASK_47 T47.1–T47.5 di atas audit pemetaan `docs/internal/audit/TASK_47_AUDIT_T47.0.md`. Ia bukan klaim persetujuan maintainer: review maintainer per alat tetap terbuka (Definition of Done TASK_47).

## 1. Ruang lingkup

Permukaan yang dikonfirmasi adalah lima alat observabilitas baca-saja pada executable existing `cmd/gotorch-mcp`, diaktifkan hanya lewat `-runtime-config` yang sama dengan alat runtime TASK_46 (default-off, fail-closed saat konfigurasi invalid):

| Alat | Argumen (skema ketat) | Sumber TASK_21 | Cakupan akses |
| --- | --- | --- | --- |
| `get_runtime_health` | tanpa argumen | `CollectHealth` + `HealthSnapshot.Validate` | Agregat proses, role per-alat |
| `get_runtime_metrics` | tanpa argumen | `Registry.Snapshot()` atas tiga metrik allowlist | Agregat proses, role per-alat |
| `get_inference_run_summary` | `run_id` wajib | Store metadata-only di adapter (`observability.NewCorrelationID`, `Classify`) | Caller-scoped (pemilik run) |
| `list_runtime_events` | `limit`/`offset` terbatas | `LogRecord` audit TASK_46 yang sudah diredaksi, ring retensi adapter | Caller-scoped (principal field sendiri) |
| `get_slo_summary` | tanpa argumen | `EvaluateSLOs` atas SLO terkonfigurasi operator | Agregat proses, role per-alat |

Kelima alat: hanya jalur modern `tools/list` (legacy membekukan lima alat dokumentasi), dibungkus satu event audit TASK_21 per panggilan, respons melalui batas output alat runtime existing (tolak utuh di atas 64 KiB), dan berhenti di gerbang `ctx.Err()` dengan `request cancelled` generik sebelum kerja kueri.

## 2. Matriks otorisasi terkonfirmasi

| Dimensi | Perilaku terpasang | Bukti |
| --- | --- | --- |
| Default | Runtime tools nonaktif tanpa `-runtime-config`; alat observabilitas tidak diiklankan dan semua panggilan denied | Test iklan disabled (T47.1) |
| Autentikasi | Principal terverifikasi dari lapisan transport TASK_46 (`RuntimeCaller` di context): snapshot bearer startup constant-time, trusted header hanya bila dinamai konfigurasi operator, env stdio `GOTORCH_MCP_STDIO_CALLER` hanya untuk proses anak yang diluncurkan operator. Header dari pemanggil sendiri tidak pernah dipercaya | `runtime_auth.go` (TASK_46), matriks T47.4 |
| Otorisasi | `RuntimePolicy.ToolAllowed` per alat, default deny; nama kelima alat wajib lolos `knownTools` saat startup, tool enabled tanpa role ditolak | `runtime_policy_validate.go`, `TestObservabilityToolPolicyValidation`, `TestObservabilityPerToolPolicyT474` |
| Tanpa oracle | Pemanggil tak terautentikasi, role salah, run tak dikenal/kedaluwarsa/format salah/milik principal lain semuanya mengembalikan pesan identik `request denied` | `TestGetInferenceRunSummaryCrossCallerNoOracle`, matriks auth T47.4 |
| Agregat vs scoped | Health/metrics/SLO adalah agregat satu proses yang digerbang role dan tidak membawa dimensi principal apa pun; run dan event difilter principal terverifikasi. Ini dinyatakan pada dokumentasi publik, bukan disembunyikan | `TestObservabilityCallerScopingAggregatesT474` |
| Iklan | `get_runtime_metrics` hanya diiklankan bila registry terikat; run summary hanya bila run store terikat; events hanya bila audit ring terikat. Ketiadaan wiring berarti ketiadaan iklan, bukan iklan rusak | `observabilityToolDefinitions`, test iklan T47.1/T47.2 |

## 3. Semantik data terkonfirmasi

- **Health**: proyeksi allowlist (liveness/readiness/state/reason/degraded/draining/goroutines/FD dengan flag `available`/mappings/antrean `inference` terukur berkapsitas 0-tak-diketahui/`truncated_queues`). Dimensi yang tidak dimiliki proses MCP (workers/sessions/cache) tidak diproyeksikan dan tidak dilaporkan sebagai nol terukur. Ready mengikuti runtime model terikat yang benar-benar Ready, mengikuti preceden gateway.
- **Metrik**: kumulatif sejak start proses (snapshot TASK_21 tidak membawa timestamp; tidak ada jendela bergulir atau laju). Allowlist persis tiga metrik — `gotorch_generation_tokens_total{kind=decode}`, `gotorch_tool_calls_total{outcome}`, `gotorch_tool_duration_seconds{outcome}` — masing-masing dengan kind/unit/deskripsi/agregasi dari definisi TASK_21. `available=false` (tanpa series) berbeda dari nol terukur dan dibuktikan test khusus. Panggilan metrik mencatat dirinya sesudah snapshot responsnya. Pencatatan memakai klasifikasi audit existing agar outcome `success/error/cancelled/denied` dapat direkonsiliasi dengan evaluator SLO.
- **Run summary**: hanya metadata panggilan sinkron (alias, model/revision, backend aktual, waktu, durasi, token bila tersedia, cap token, finish reason, kategori error tertutup). Run gagal tercatat metadata-only tetapi respons error tetap teks generik TASK_46 tanpa `run_id`. Retensi mengikuti `RetentionConfig` (TTL sweep malas + kapasitas di-clamp 1–1024, drop-oldest) dan hanya in-memory.
- **Events**: hanya record audit milik pemanggil yang sudah diredaksi `Logger` sebelum disimpan; proyeksi membuang principal/correlation/trace. Paginasi `limit` default 20 maksimum 50, `offset` maksimum 256, atas snapshot ring konsisten. Panggilan list itu sendiri muncul pada daftar berikutnya sebagai event auditnya sendiri.
- **SLO**: hanya definisi operator (`slo_definitions`, maksimum 16, tervalidasi startup termasuk nama unik dan penolakan saat disabled). `ReferenceSLOs()` tidak diekspos otomatis. Input dibangun hanya bila dibutuhkan (memori hanya untuk SLO `memory_budget`); `window_seconds` adalah ambisi konfigurasi deployment yang dievaluasi evaluator atas snapshot kumulatif/titik-waktu — dinyatakan pada dokumentasi. State dibatasi `met|breached|insufficient_data`; ketiadaan data tidak pernah menjadi `met`.

## 4. Privasi dan redaksi terkonfirmasi

Kontrak TASK_21 yang dipakai memang tanpa field teks bebas untuk event/span, dan `RedactRecord` mengganti nilai kunci sensitif, kredensial-terlihat, dan tipe non-skalar, mereduksi path ke basename yang diperiksa, dan mencabut query/fragment URL. Adapter MCP tidak menambahkan pengecualian apa pun:

- Canary prompt, completion/output, isi dokumen, token gaya `sk-`, kredensial `password=`, dan path Windows ditanam melalui inferensi nyata dan record audit langsung pada T47.4; tidak satu pun muncul pada respons kelima alat maupun record tersimpan di ring, kecuali basename path yang memang lolos menurut kontrak TASK_21.
- Tidak pernah diekspos: isi prompt/completion/dokumen/tool payload, token/secret/header/env mentah, path filesystem, identitas korelasi lintas principal (`tenant_id`/`session_id`/`request_id`/`worker_id`), trace ID sebagai alat lookup, detail host di luar hitungan health yang dinyatakan, dan estimasi workspace internal.
- Satu-satunya pengecualian konten yang disengaja adalah respons sinkron `run_bounded_inference` itu sendiri (kontrak TASK_46: output dikembalikan kepada pemanggilnya sebagai data tak tepercaya). Ia tidak masuk ke run store, event, metrik, health, atau SLO.

## 5. Batas biaya terkonfirmasi (T47.4)

Benchmark smoke (`observability_bench_test.go`, `-benchtime=1000x`–`2000x`, host lokal Windows AMD64 Ryzen 5 5600G, Go 1.27.4; ns/op di host ini bernoise besar sehingga dinyatakan sebagai rentang):

| Kueri | Rentang terukur | Alokasi |
| --- | --- | --- |
| `get_runtime_health` | ~14 µs/op | ~3 KB/op |
| `get_runtime_metrics` | ~75–260 µs/op | ~12.8 KB/op |
| `list_runtime_events` | ~110–330 µs/op | ~12.7 KB/op |
| `get_inference_run_summary` | ~80 µs/op | ~3 KB/op |
| `get_slo_summary` (health) | ~46 µs/op | ~4.6 KB/op |
| `get_slo_summary` (memory) | ~4.6 ms/op | ~3.5 KB/op |
| Overhead teraudit tambahan per panggilan setelah perbaikan ring | orde puluhan µs | ~5.6 KB/op (sebelumnya ~183 KB/op karena salinan slice per Emit pada ring penuh) |

Kuering non-memori berada pada skala mikrodetik relatif terhadap anggaran inferensi (timeout detik dan kerja generasi CPU), sehingga tidak bersaing material. Pengumpulan memori titik-waktu (dengan biaya `ReadMemStats` terdokumentasi) hanya dibayar bila operator mendeklarasikan SLO `memory_budget`.

## 6. Bukti verifikasi penutup (sesi T47.5)

| Pemeriksaan | Hasil |
| --- | --- |
| `gofmt -l cmd/gotorch-mcp src/observability` | bersih (tanpa output) |
| `go vet ./cmd/gotorch-mcp/... ./src/observability/...` | lulus |
| `go test ./... -count=1` | **PASS seluruh modul** (termasuk `cmd/gotorch-mcp`, `src/observability`, `src/gateway`, `src/inference`) |
| `CC=gcc go test -race ./cmd/gotorch-mcp/... ./src/observability/... -count=1` | PASS lokal Windows AMD64 |
| `CGO_ENABLED=0 go build ./...` windows/amd64, linux/amd64, linux/arm64 | lulus ketiganya |
| `powershell -NoProfile -File .github/scripts/validate-docs.ps1` | lulus (“Validasi dokumentasi dan cakupan API lulus”) |
| Benchmark T47.4 (`observability_bench_test.go`) | PASS smoke; angka pada §5 |

Inventaris test relevan: `observability_tools_test.go` (health/metrics/policy), `observability_runs_events_test.go` (run/events/scoping/canary), `observability_slo_test.go` (SLO per sumber + validasi deklarasi), `observability_verification_test.go` (matriks T47.4), `observability_bench_test.go` (overhead). Race dan cross-build lokal bukan pengganti matriks native CI kanonis (AGENTS.md §6): eksekusi native Linux AMD64/ARM64 tetap milik CI saat push dan **tidak diklaim** oleh record ini.

## 7. Risiko residual dan keterbatasan

- Seluruh retensi observabilitas (metrik kumulatif, run summary, event ring) bersifat in-memory satu proses: restart menghilangkan semuanya. Tidak ada persistensi, exporter baru, atau dashboard yang diotorisasi TASK_47.
- Basis metrik/SLO berbasis metrik adalah kumulatif sejak start; laju atau jendela bergulir terjadwal memerlukan recording-rule exporter eksternal di luar cakupan ini dan tidak diklaim.
- Riset konformansi memakai klien RPC in-process dan fixture backend palsu pada batas `ModelBackend`; tidak ada klien MCP independen eksternal yang dijalankan terhadap permukaan ini. Paritas inferensi checkpoint nyata tetap gerbang env-gated milik TASK_46 dan tidak berubah oleh TASK_47.
- Biaya kueri SLO memori didominasi `ReadMemStats` dan hanya terjadi bila operator mendeklarasikan SLO memori; tidak ada cache profil memori pada tranche ini (cache FD 5 detik mengikuti preceden gateway).
- Review maintainer per alat dan bukti native CI saat push tetap terbuka pada Definition of Done TASK_47; record ini tidak menyetujui dirinya sendiri.

## 8. Addendum review pasca-T47.5 (2026-12-14)

Peninjauan adversarial ulang atas implementasi T47.1–T47.4 menemukan dan memperbaiki cacat berikut (tidak ada yang mengubah kontrak alat yang terdokumentasi):

| Temuan | Perbaikan | Bukti |
| --- | --- | --- |
| `boundedAuditRing` nilai-nol menimpa kapasitas preset ke minimum, dan field `capacity` dapat menunjuk di luar slice teralokasi pada konstruksi tak lazim | Init malas mempertahankan kapasitas preset yang sah (di-clamp) dan kapasitas efektif selalu `len(records)` teralokasi | `TestBoundedAuditRingZeroValueReview` |
| `runtimeRunStore` nilai-nol akan panic pada penugasan map nil saat insert pertama | Init malas map + clamp kapasitas di dalam mutex insert | `TestRuntimeRunStoreZeroValueReview` |
| Handler SLO mengindeks `evaluations[i]` tanpa penjaga panjang terhadap kontrak `EvaluateSLOs` | Penjaga panjang eksplisit mengembalikan `runtime observability unavailable` generik | Penjaga di `callGetSLOSummary`; suite SLO lulus |
| Health menghitung runtime Ready/queuing dari **seluruh** alias terikat, termasuk alias di luar allowlist policy pada konstruksi langsung | Ready dan `QueueDepth` kini difilter daftar alias allowlist policy (`QueueDepth(aliases...)`); `ReadyCount` yang tak terpakai dihapus | `TestHealthReadyOnlyAllowlistedAliasesReview` |
| Pointer `TokensGenerated` record run berbagi variabel pemanggil | Record menyimpan salinan nilai token tersendiri | Suite run summary lulus |
| Pembalik urutan event memakai comparator indeks `sort.SliceStable` yang rapuh dibaca | Loop pembalik eksplisit | Suite events lulus |
| Indeks definisi metrik allowlist dapat kehilangan nama secara diam-diam bila katalog TASK_21 berubah | Test kelengkapan allowlist (kind valid + unit + deskripsi) | `TestRuntimeMetricAllowlistCompleteReview` |
| Kode mati (`calls` tak terpakai) tertinggal di test cancellation T47.4 | Dihapus | `go vet` bersih |

Area yang ditinjau dan dinyatakan tanpa temuan materiil: penyebaran principal/otorisasi di kelima handler, filter scoping event/run (termasuk principal kosong dan field principal non-string), sweep TTL store, validasi konfigurasi SLO, wiring tee audit di `main.go` termasuk pembuatan ulang instance server dengan model, dan konsistensi dokumentasi publik dengan perilaku terpasang (divalidasi `validate-docs.ps1`).
