# TASK_21 — Verifikasi T21.7 (overhead, kegagalan, platform)

Tanggal pengukuran: 2026-12-08. Lingkungan: Go 1.27.4, Windows AMD64,
AMD Ryzen 5 5600G (`-12` = GOMAXPROCS runtime terdeteksi 12), repo pada
working tree T21.0–T21.7 belum di-commit.

## Overhead instrumentasi (terukur)

Perintah:
`go test ./src/observability/ -run '^$' -bench . -benchmem -benchtime 200000x -count=1`

| Benchmark | ns/op | B/op | allocs/op | Catatan |
|---|---:|---:|---:|---|
| SpanStartEndNoRecorder | 604.1 | 800 | 6 | root span dari konteks kosong per iterasi |
| SpanStartEndNopRecorder | 652.1 | 800 | 6 | sama + recorder no-op |
| SpanStartEndMemoryRecorder | 668.4 | 800 | 6 | sama + ring buffer in-memory |
| SpanStartEndChildMemoryRecorder | 505.8 | 768 | 5 | span anak dari trace induk yang ada |
| RegistryIncParallel | 146.7 | 24 | 2 | 12 goroutine, satu mutex registry |
| RegistryObserveParallel | 151.1 | 24 | 2 | histogram, kontensi sama |
| LoggerRedactJSON | 7245 | 3804 | 46 | redaksi + marshal JSON sinkron ke discard |
| AsyncSinkEmit | 221.5 | 0 | 0 | enqueue saja; pengiriman di goroutine lain |

Interpretasi (bukan klaim universal): biaya span didominasi pembuatan
identifier acak (`crypto/rand`) dan alokasi konteks, bukan recorder-nya
(selisi MemoryRecorder vs NoRecorder <10%). Biaya log sinkron JSON
(~7.2 µs) jauh di atas enqueue asinkron (~0.22 µs) — jalur panas harus
memakai `AsyncSink`, dan sinkron hanya untuk sink cepat yang disengaja.
Angka benchmark adalah bukti lokal satu mesin; CI tidak menggerbang pada
angka ini (flaky), tetapi regresi orde-besar akan terlihat bila suite
benchmark dijalankan ulang dengan perintah yang sama.

Multi-node timing tidak diukur di sini: tidak ada host kedua pada
lingkungan ini. Jalur lintas-prosesnya sendiri (gateway → HTTP worker
loopback) dibuktikan fungsional oleh test distribusi T21.2; biaya
jaringannya didominasi transport HTTP itu sendiri, dan header propagasi
adalah tiga field kecil per request.

## Matriks kegagalan dan batas (teruji)

| Skenario | Bukti (test) |
|---|---|
| Antrean log penuh, sink lambat | `TestAsyncSinkBoundedDropAndFlushOnClose` (Emit tidak memblokir, dropped terhitung), fallback sinkron `TestAsyncSinkDeliverSyncFallback` |
| Sink log error dan panic | `TestAsyncSinkFailuresAndPanicsCountedNotThrown`, `TestLoggerDropsBelowLevelAndCountsFailures` (termasuk panic sink) |
| Exporter metrik gagal | `TestExporterFailureDoesNotCorruptRegistry` (pencatatan berikutnya tetap utuh; writer error tidak merusak) |
| Kardinalitas metrik di bawah beban konkuren | `TestRegistrySaturationUnderLoad` (series tepat di batas, penolakan terhitung) |
| Sampling trace | `TestSamplingRecorderEnforcesSampledFlag` (unsampled terbuang terhitung, sampled lolos, pewarisan flag utuh) |
| Redaksi default | `TestRedactRecordAdversarialFixtures` (prompt/completion/dokumen/kredensial/token/URL/path/nested/[]byte/control tidak bocor ke JSON output) |
| Akses diagnostik/profil | `TestHealthPublicMinimalAndProfileGating` (healthz publik minimal, diagnostics 403 tanpa scope, profil 403 tanpa scope profile, 200 dengan scope profile) |
| Shutdown menguras antrean | `TestAsyncShutdownFlushRedactedLog` (Close menguras, output teredaksi, delivered terhitung) |
| Recorder span penuh | `TestMemoryRecorderRingAndStats` (ring membuang tertua, dropped terhitung) |
| Memori sampler penuh/kedaluwarsa | `TestMemorySamplerBoundedRing`, `TestAsyncSinkExpiry` |

## Platform

- Windows AMD64: suite penuh dieksekusi lokal (`go test ./...` exit 0),
  termasuk kolektor RSS psapi.
- Linux AMD64 dan Linux ARM64: cross-build `CGO_ENABLED=0` untuk
  `src/observability` dan `src/gateway` lulus; file FD Linux
  (`/proc/self/fd`) terkompilasi. Eksekusi test native ARM64 adalah
  gerbang CI yang sudah ada (`.github/workflows/ci.yml` matriks
  ubuntu-24.04-arm) dan tidak diklaim dari mesin ini.

## Batasan bukti

Overhead multi-host tidak diukur (tidak ada host kedua). Angka benchmark
adalah satu mesin Windows sesaat, bukan baseline lintas platform.
`docs/public/guides/OPERABILITY.md` memuat panduan retensi operasional
per jenis telemetri.
