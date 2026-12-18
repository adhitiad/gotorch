# TASK_49 T49.10 — Prefill, Continuous Batching and Streaming Generation (Audit & Plan)

> **Status:** In Progress — audit read-only selesai; desain belum diimplementasikan. T49.10 tidak menunggu gate T48.5.
> **Prioritas:** P0
> **Tanggal:** 2026-12-17
> **Aturan:** kualifikasikan hanya perilaku yang benar-benar terimplementasi. Nama konfigurasi (`ContinuousBatchConfig`) bukan bukti iteration-level batching.

## 1. Yang SUDAH ada (audit butir 1 — jangan dibangun ulang)

### 1.1 Scheduler bounded + admission + fairness (sudah nyata)

| Komponen | File | Perilaku terbukti |
|---|---|---|
| `RequestScheduler` | `scheduler.go`, `scheduler_submit.go`, `scheduler_lifecycle.go`, `scheduler_part2.go` | Worker tetap, antrean terbatas, hasil idempoten dengan cache FIFO berbatas (`CompletedCacheSize`, default 1024), `Stop` melepas waiter/quota |
| Admission | `scheduler_admission.go` (`AdmissionConfig`: MaxQueue, MaxQueuedTokens, MaxActiveRequests/Tokens, adaptive) | Penolakan deterministik saat penuh, deadline expired, reservasi quota dilepas saat cancel (`TestRequestSchedulerCancellationReleasesReservation`) |
| Fair queue | `scheduler_fair.go` (`FairQueue`, `FairnessConfig`) | Prioritas per kelas + deadline expiry (`TestFairQueuePriorityAndDeadlineExpiry`) |
| Tenant/quota | `scheduler_tenant.go` | Idempotensi ter-namespace per tenant/principal, quota ditegakkan (`TestSchedulerQuotaEnforced...`) |
| Adaptive | `scheduler_adaptive.go` | Penyesuaian berbasis `QueueWaitP95MS`/memory pressure (input eksplisit pemanggil) |

### 1.2 "Continuous batching" yang ada BUKAN iteration-level (fakta kunci)

`ContinuousBatchConfig` (`scheduler_batch.go:7-16`) menyatakan sendiri:

> *"Batch hanya berisi request yang CompatibilityKey-nya sama persis. ExecuteConcurrent menjalankan anggota batch secara bersamaan pada goroutine terpisah (stream inkremental independen per request); tanpa itu anggota batch dieksekusi sekuensial oleh satu worker. **Tidak ada kernel batched/padded: setiap request tetap mengeksekusi forward batch-efektif-1 miliknya sendiri.**"*

Artinya yang terimplementasi adalah **pengelompokan request + eksekusi konkuren stream independen**, bukan decode iteration-level (satu langkah forward melayani banyak request yang sedang decode dengan admission di tengah generasi). Keduanya sah, tetapi tidak boleh tertukar klaimnya (butir 2 T49.10).

### 1.3 Chunked prefill sudah ada di generation layer

`generation.Generator.PrefillChunkSize` (`generate.go:64-66,164-203`): prompt panjang dibagi chunk terbatas **sebelum token output pertama**, diproses bertahap dengan `prepareCache` per chunk. Ditambah cap grouping `ChunkPrefillTokens` di scheduler. Jadi butir 3 ("tambah chunked prefill hanya bila bukti menuntut") sebagian besar sudah terimplementasi — yang belum ada adalah **bukti workload** kapan chunking membantu vs merugikan (TTFT vs inter-token), bukan mekanismenya.

### 1.4 Streaming token delivery sudah ada di tiga lapisan

| Lapisan | API | Semantik |
|---|---|---|
| `generation.Generator.GenerateStream` | callback `emit(GenerationResult) error` sinkron per token | Emit error menghentikan generasi; stage prefill/decode ter-trace |
| `inference.TextGenerator.GenerateStream` | sama, di atas Generator | **Diserialisasi** per generator (`mu sync.Mutex`, `generateStreamLocked`) karena RNG + ForwardFn dapat memegang state per-request |
| `app/serving` stream | `StreamInferencer.InferStream` opsional → NDJSON per event | Timeout request, flush header awal agar disconnect terdeteksi, budget `MaxResponseBytes` (event raksasa ditolak tanpa materialisasi JSON penuh), header `no-store` |

### 1.5 Isolasi per-request sudah ada bukti tes

| Tes | Membuktikan |
|---|---|
| `TestRequestSchedulerLoadNoCrossContamination` | Beban konkuren tidak mencampur hasil antar request |
| `TestGGUFIncrementalStreamIsolationAndConcurrency` | Stream GGUF terisolasi dan aman konkuren |
| `TestGGUFIncrementalEOSStopAndCancellation`, `...ContextLimitMidStreamTransactional` | Cancel/limit di tengah stream bersifat transaksional |
| `TestSchedulerIdempotencyNamespacedByTenant` (+principal) | Replay idempoten tidak bocor lintas tenant |
| `ggufStreamState.broken/poison()` | Stream yang gagal setelah state maju **diracuni** dan langkah berikut wajib gagal — tidak mengonsumsi token dua kali |

## 2. Gap analysis (butir 2–6)

| # | Gap | Keadaan sekarang | Yang dibutuhkan T49.10 |
|---|---|---|---|
| B1 | **Iteration-level continuous batching belum ada** | Batch = grup se-CompatibilityKey dieksekusi sekuensial atau konkuren per-worker; tiap request forward batch-1 sendiri (`scheduler_batch.go:12-13`) | Desain eksplisit: satu iteration melayani N request decode aktif + admission request baru di batas iteration, dengan grouping kompatibel, isolasi state per request, fairness, backpressure. **Hanya** dibangun bila profil B4 menunjukkan grouping saat ini tidak cukup |
| B2 | Serialisasi `TextGenerator` membatasi konkurensi | `Generate/GenerateStream/GenerateBatch` terkunci satu per satu — benar untuk RNG/ForwardFn stateful, tetapi throughput per generator = 1 request | Dokumentasikan sebagai batas terdeklarasi (bukan bug): konkurensi datang dari banyak generator/scheduler worker. Jangan "perbaiki" dengan melepas kunci tanpa memisahkan RNG/cache per request dan membuktikan isolasi |
| B3 | Semantik streaming belum terdefinisi sebagai satu kontrak | Potongan-potongan sudah baik (emit error stop, timeout serving, disconnect via ctx, poisoned stream) tetapi tersebar di 3 lapisan tanpa tabel semantik tunggal | Satu tabel kontrak: ordering token, cancel, client disconnect, queue limit, timeout, error parsial (token sudah terkirim sebelum gagal — apa yang klien lihat) |
| B4 | Pengukuran multi-concurrency belum sistematis | Ada potongan bagus: `t30_perf_test.go` (TTFT p50/p95, inter-token), `benchmark_t12_4_test.go` (queue-p95), `BenchmarkT20GenerateInterTokenLatency` (p50/p95/p99 + RSS) — tetapi pada beban/konkurensi yang tidak dipin satu seri | Seri pengukuran terpin yang sama: konkurensi 1/2/4/8/16 × (TTFT, inter-token p50/p95, throughput, queue delay, tail) untuk scheduler saja dan scheduler+batch; pisahkan throughput vs latency (tidak saling menyiratkan) |
| B5 | Chunked prefill tanpa keputusan berbasis bukti | Mekanisme ada (`PrefillChunkSize`); tidak ada record kapan mengaktifkan | Ukur TTFT+inter-token dengan chunking on/off pada prompt panjang di seri B4; aktifkan sebagai rekomendasi konfigurasi hanya dari data itu |
| B6 | Statistik runtime tidak membawa latensi | `SessionStats` hanya counter (submitted/completed/failed/rejected/active) — pantas untuk counter, bukan latensi | Latensi tetap di harness pengukuran (B4) dan/atau observability tracer yang ada (`StagePrefill/StageDecode`), jangan tambahkan pipeline telemetri baru |

## 3. Desain sasaran B1 (hanya bila B4 membenarkannya)

Prinsip yang tetap berlaku untuk desain apa pun di T49.10:

1. **Admission di batas iteration**, bukan saat request masuk saja: request baru hanya bergabung pada iteration boundary; yang sedang decode tidak pernah di-preempt di tengah langkah.
2. **Grouping kompatibel** memakai `CompatibilityKey` yang sudah ada (sama persis) — jangan longgarkan menjadi "model sama saja".
3. **Isolasi state** per request memakai mekanisme yang sudah terbukti (ggufStreamState/KVState per stream + poison-on-error); kegagalan satu request tidak menyentuh cache request lain.
4. **Fairness/backpressure** reuse `FairQueue` + `AdmissionConfig` yang ada; tidak ada scheduler paralel baru.
5. **Prefill** request baru tidak boleh mendominasi iteration decode yang sedang jalan — di sinilah `ChunkPrefillTokens`/`PrefillChunkSize` yang ada menjadi tuasnya, ditentukan oleh B5.

Baru setelah B4 selesai keputusan "implementasikan B1" atau "pertahankan grouping sekarang + dokumentasikan batasnya" boleh diambil. Keduanya adalah hasil T49.10 yang sah; yang tidak sah adalah mengklaim B1 dari konfigurasi `ContinuousBatchConfig` yang sekarang.

## 3b. Kontrak streaming tunggal (B3, ditetapkan 2026-12-18)

| Aspek | `generation.Generator.GenerateStream` | `inference.TextGenerator.GenerateStream` | `app/serving` StreamInferencer |
|---|---|---|---|
| Urutan token | `emit` sinkron per token, urut | sama; diserialisasi mutex per generator (RNG + ForwardFn stateful) | event NDJSON urut sesuai emit |
| Cancel | ctx diteruskan ke langkah; cancel menghentikan generasi | sama | ctx request; cancel menutup stream |
| Client disconnect | n/a | n/a | header di-flush awal agar disconnect terdeteksi; ctx batal |
| Queue/limit | n/a | n/a | `MaxResponseBytes`; event raksasa ditolak tanpa materialisasi JSON penuh |
| Timeout | ctx pemanggil | ctx pemanggil | timeout request |
| Error parsial | token yang sudah di-emit tetap terlihat klien; error dikembalikan setelahnya; stream GGUF yang gagal setelah maju di-*poison* sehingga langkah berikutnya gagal (tidak mengulang/mengonsumsi token dua kali) | sama | event error NDJSON setelah event token, lalu koneksi ditutup |

Batas yang dinyatakan: `TextGenerator` sengaja serial per instance (B2) — konkurensi datang dari banyak generator/worker scheduler, bukan dari melepas kunci.

## 3c. Seri pengukuran konkurensi terpin (B4/B5)

**Metode:** `BenchmarkRequestSchedulerQueueLatency` diperluas menyapu submitters {1,2,4,8,16} × workers {1,2,4}; Windows AMD64 Ryzen 5 5600G, Go 1.27.4, `-benchtime=100ms -count=1` (satu sesi; persentil dari gelombang konkuren). Gen: 2 token baru, prompt 8 byte.

| Submitters | Workers | queue p50/p95 (ns) | total p50/p95 (ns) |
|---:|---:|---:|---:|
| 1 | 1 | 0 / 0 | 2.004.500 / 2.998.700 |
| 2 | 1 | 999.100 / 3.005.000 | 3.004.100 / 5.026.800 |
| 4 | 1 | 3.000.900 / 6.509.600 | 5.021.000 / 8.523.400 |
| 8 | 1 | 6.883.200 / 15.017.700 | 8.769.300 / 18.681.100 |
| 16 | 1 | 14.541.500 / 33.583.300 | 18.071.000 / 35.589.800 |
| 16 | 4 | 9.022.700 / 43.495.800 | 22.550.700 / 65.560.400 |

Temuan: antrean dan total latency tumbuh linear terhadap konkurensi, dan menambah worker **tidak** menurunkan total latency material karena service diserialisasi `TextGenerator` (B2) — konsisten dengan klaim audit. Throughput dan latency tidak saling menyiratkan: tabel ini hanya latency/antrean. Angka satu sesi ini adalah baseline terpin, bukan klaim stabilitas lintas mesin.

## 3d. Keputusan B1 dan status B5 (2026-12-18)

**B1: dipertahankan (tidak implementasi iteration-level batching).** Bukti §3c: antrean/total latency tumbuh linear terhadap konkurensi dan worker tambahan tidak menurunkan latency material karena service diserialisasi per `TextGenerator`. Iteration-level batching tanpa kernel batched/padded tidak akan menaikkan throughput, dan kernel semacam itu belum ada (audit §1.2). Yang dijaga: `ContinuousBatchConfig` tidak boleh diklaim sebagai iteration-level; batasnya sekarang terdokumentasi di sini dan di §1.2.

**B5: terukur (2026-12-18).** Akar kegagalan `sampling logit NaN is not finite` adalah fixture benchmark yang degenerate: `buildBenchGGUF` mengisi tensor dengan pola byte mentah (mis. `0x21212121` ≈ 1,6e-19) yang underflow ke nol di sepanjang forward. Fixture diperbaiki memakai float32 wajar [0,5, 2,0] (`benchmark_t30_test.go`); NaN hilang dan `GenerateIDs` berhasil. (Catatan: bobot yang underflow total hingga nol masih dapat menghasilkan NaN di suatu titik forward; itu observasi ketahanan, bukan regresi yang diklaim.)

`BenchmarkChunkedPrefillGGUF` dengan `-benchtime=1x -count=3` (prompt 64 token, model sintetik): unchunked median ~14,1 ms (13,4/14,1/15,2) vs chunk8 median ~30,0 ms (16,9/30,0/31,6; sampel terbaik pun 16,9 > unchunked). Mode `-benchtime=300ms` pada benchmark ini menghasilkan angka harness yang tidak masuk akal (b.N=1e9, ns/op ~0,01) sehingga tidak dipakai. Kesimpulan: chunking **tidak** dibenarkan untuk prompt pendek ini; mekanisme tetap tersedia untuk prompt panjang/ interaktivitas yang belum diukur.

**B6/isolation:** isolasi per-request pada level grouping sekarang terbukti (§1.5); isolasi di bawah B1 tidak berlaku karena B1 tidak diimplementasikan.

## 3e. Desain implementasi B1 (permintaan owner 2026-12-18; prasyarat belum ada)

Kesimpulan analisis: B1 **tidak dapat** diimplementasikan sebagai perubahan terbatas karena `generation.Generator` tidak memiliki API per-step (hanya `Generate`/`GenerateStream` yang memiliki seluruh loop). Implementasi setengah jadi akan membuat scheduler paralel kedua atau klaim batching palsu, yang dilarang aturan T49.10 dan AGENTS.md.

Slice implementasi yang benar (berurutan, masing-masing dengan parity test):

1. **Step API internal di `generation`** (refactor murni, tanpa perubahan perilaku): pecah `GenerateStream` menjadi state machine `start(prompt) -> prefillChunks -> step(token) -> done`, dengan state per-request (cache KV, posisi, RNG, stop condition, token keluar). Parity gate: hasil `GenerateStream` lama vs stepper bit-identik untuk prompt/stop yang sama (`TestKVForwardPrefillThenDecodeMatchesFullForward` diperluas).
2. **Loop iteration-level di `scheduler`** yang memakai `FairQueue` + `AdmissionConfig` yang ada: satu iteration = satu step untuk setiap request aktif yang kompatibel (`CompatibilityKey` sama persis), admission hanya di batas iteration, tanpa preempt di tengah langkah. Tidak ada server/scheduler baru.
3. **Isolasi state** per request memakai state stepper di atas (poison-on-error dipertahankan): error/cancel satu request tidak menyentuh request lain.
4. **Chunked prefill** memakai `PrefillChunkSize`/`ChunkPrefillTokens` pada admission prefill agar request baru tidak mendominasi iteration decode.
5. **Ukur ulang §3c** dengan B1 aktif (submitters × workers), laporkan throughput dan latency terpisah; pertahankan hanya bila material (≥10%) dan tanpa regresi latency kecil.

**Slice 1: SELESAI (2026-12-18).** `src/generation/stepper.go` menambahkan `stepState` internal (`newStepState`, `Step`, `Done`, `Results`, `Close`) yang memecah loop `GenerateStream` menjadi satu iteration per panggilan tanpa perubahan perilaku. `GenerateStream` kini ditulis di atas stepper. Parity gate: seluruh suite `generation` dan `inference` hijau, ditambah `TestStepperMatchesGenerateStream` yang membandingkan token/logprob stepper vs `GenerateStream` dan memastikan `Step` setelah selesai bersifat no-op.

**Slice 2: SELESAI (2026-12-18).** `RequestScheduler` (scheduler yang sama, bukan scheduler baru) mendapat mode iteration-level: `StepInferFunc` + `EnableIterationSteps` (`src/inference/scheduler_iteration.go`). Loop: admission hanya di batas iteration dari `FairQueue` yang ada dengan batas `AdmissionConfig` (`MaxActiveRequests`, `MaxActiveTokens`), satu step per request aktif per iteration, penyelesaian per request via `finishRequest` yang dipakai bersama jalur worker biasa. `Stop` menyelesaikan request aktif dengan error agar shutdown berbatas. Syarat aktivasi: fungsi non-nil, `Workers == 1`, tidak digabung continuous batching. Tes: `TestIterationStepsAdmitsAtBoundaries` (admission hanya saat slot bebas, urutan step 0..2), `TestIterationStepsIsolatesFailures` (error satu request tidak menyentuh yang lain), `TestIterationStepsStopFinishesActive`, `TestEnableIterationStepsValidation`.

Bug ditemukan suite penuh dan diperbaiki: cabang Stop memanggil `finishRequest` (yang mengunci `s.mu`) saat lock masih dipegang → deadlock. Perbaikan: request aktif dilepas dari himpunan, lock dilepas, lalu diselesaikan. Tes iteration dijalankan 5× berturut lulus dan suite inference penuh hijau (3,8 s).

**Belum:** slice 5 (ukur ulang seri konkurensi dengan mode iteration aktif) dan penyambungan `generation.stepState` (masih internal) ke `StepInferFunc`.

## 4. Acceptance checklist (tetap terbuka)

- [ ] Request konkuren terisolasi dan bounded — **sebagian besar terbukti** (§1.1, §1.5); isolasi di bawah iteration-level batching (B1) belum ada karena B1 belum ada.
- [ ] Perilaku streaming/cancellation/backpressure teruji sebagai satu kontrak — potongan teruji (§1.4–1.5); tabel kontrak tunggal (B3) belum ada.
- [ ] Throughput dan latensi dilaporkan terpisah pada banyak tingkat konkurensi — harness ada (§B4); seri terpin belum dijalankan.
- [ ] Tidak ada implikasi dukungan multi-host — **terjaga**: semua jalur di atas single-process.

---
*T49.10 status: [x] Audit scheduler/batch/streaming yang ada · [x] Klarifikasi "continuous batching" saat ini ≠ iteration-level · [x] Gap analysis B1–B6 · [x] Desain sasaran berprinsip · [x] Seri pengukuran multi-concurrency (B4, §3c) · [x] Tabel kontrak streaming (B3, §3b) · [x] Keputusan B1 berbasis bukti (pertahankan grouping, §3d) · [~] B5 chunked prefill on/off (terblokir: benchmark gagal NaN) · [ ] Acceptance terpenuhi*
