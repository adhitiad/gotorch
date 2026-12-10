# P24 Closeout — Differential, Race, Overload, Long-Duration & Benchmark Evidence

Tanggal: 2026-12-09. Scope: item terakhir P24 (P24-008) di atas
implementasi scheduler/batch/KV TASK_20 (T20.0–T20.7). Dokumen ini
catatan bukti; status tugas tetap di `TASK.md` / `TASK_20.md`.

## 1. Differential correctness

- Chunked-prefill vs referensi: `TestGeneratorChunkedPrefillMatchesReference`
  lulus sebagai bagian suite inference sesi ini (differential yang
  sudah ada sejak T20.7, dijalankan ulang).
- Batch vs sekuensial: `TestRunBatchSequentialPreservesOrderAndCancellation`,
  `TestGGUFGeneratorGenerateBatch*`, dan suite `TestBatch*` lulus —
  urutan hasil batch dipertahankan dan error satu item tidak
  mencemari item lain.
- Idempotensi scheduler: `TestRequestSchedulerIdempotencyNoDuplicateExecution`
  dan varian tenant/principal lulus — requestID yang sama tidak
  mengeksekusi dua kali, namespace tenant memisahkan kunci.
- Jalur non-batch lokal tetap tersedia dan teruji sebagai jalur
  default (seluruh suite inference/gateway hijau tanpa konfigurasi
  batching apa pun).

## 2. Overload, fairness, long-duration

- Overload deterministik: `TestRequestSchedulerOverloadAndCancellation`,
  `TestRequestSchedulerQueueFullDeterministic`, antrean penuh
  gateway (429) — lulus pada suite sesi ini.
- Fairness/starvation: `TestFairQueueAgingPreventsStarvation`,
  `TestFairQueuePriorityAndDeadlineExpiry`, router fair sesi
  gateway — lulus.
- Long-duration: `TestRequestSchedulerLongDurationBounded` lulus
  dalam suite; soak opt-in sesi ini:
  `GOTORCH_SOAK_DURATION=30s TestT18ModelLifecycleSoakOptIn` —
  PASS, 49.665 iterasi load/unload dengan goroutine stabil 2→2.
  Soak gateway 30 detik dari sesi kualifikasi P22 (289.200 iterasi,
  goroutine 3→6 dalam toleransi) tetap menjadi bukti pelengkap.

## 3. Race

`CC=gcc go test -race` lulus untuk subset scheduler/batch/chunked/
fair di `src/inference`, suite fault gateway `TestT18Gateway*`,
subset KV/prefix di `src/generation`, dan seluruh paket
`src/scheduler`. Race Windows tanpa override CC=gcc gagal pada
linker zig bawaan host (keterbatasan lingkungan yang sama seperti
dicatat sebelumnya), bukan kegagalan test.

## 4. Benchmark reproduksibel (sesi ini, -benchmem)

Host: Windows AMD64, Ryzen 5 5600G, Go 1.27.4.

- `BenchmarkT20GenerateInterTokenLatency` (10x): inter-token p50
  4.0–11.0 ms dan p95 6.0–13.0 ms tergantung prompt/baru-token;
  metrik terbawa benchmark juga mencatat heap-inuse, mapped-private,
  dan RSS delta per kasus pada output benchmark itu sendiri.
- `BenchmarkRequestSchedulerQueueLatency` (10x): workers=2/submitters=8
  dan workers=4/submitters=8 keduanya ~52 ms/op per batch pengukuran
  dengan queue-p50 1.0–15.1 ms dan total-p95 ~53 ms (angka absolut
  adalah biaya harness sintetis per iterasi, bukan latensi produksi).
- Benchmark gateway dan GGUF dari sesi P22 tetap menjadi baseline
  pembanding (chat lokal 112 µs/op; load+forward fixture 592 µs/op).

Tidak ada kernel optimized baru yang dipromosikan oleh pengukuran
ini; angka-angka di atas adalah bukti regresi/karakterisasi untuk
jalur yang sudah ada, sesuai acceptance T20.7.

## 5. Penutup

Dengan differential, race, overload, long-duration, dan benchmark
di atas, P24-008 ditandai selesai. Batas yang tetap dinyatakan:
benchmark platform hanya Windows AMD64 pada host ini (Linux native
adalah job CI yang sama seperti pada P19/P22), dan bukti
multi-host gateway tetap milik P21-008 yang terbuka — P24 tidak
mengubah klasifikasi itu.
