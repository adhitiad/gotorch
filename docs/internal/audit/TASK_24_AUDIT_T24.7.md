# Audit T24.7 — Kualifikasi Conformance, Parity, Performa & Matriks Kompatibilitas

Tanggal: 2026-12-09. Scope: penutup TASK_24 (P28-008) di atas
T24.0–T24.6. Status tugas tetap di `TASK.md` dan `TASK_24.md`.

## 1. Suite conformance (satu pintu masuk)

`src/polyglot/conformance_test.go` dan `conformance_e2e_test.go`
(paket eksternal `polyglot_test`, agar impor lintas-paket tidak
mencemari paket leaf) membuktikan rantai penuh dalam satu suite:

- **Artefak**: fixture Python ter-parse/tervalidasi/ter-resolve;
  field tak dikenal ditolak; mutasi opset menjadi `unsupported`;
  digest salah menggagalkan impor tanpa publikasi; isi Safetensors
  cocok dengan skema tensor terdeklarasi; manifest legacy v1 tetap
  valid dan v1+field-v2 ditolak.
- **Negosiasi**: tabel kasus kompatibel/mismatch protokol/operasi
  hilang/bahasa go/advertisement tidak valid, dengan fallback selalu
  eksplisit pada setiap hasil.
- **End-to-end**: fixture diimpor registry dan terpublikasi sebagai
  `registry-manifest.json`; `compute.RemoteBackend` mengeksekusi
  matmul 32×32 acak lewat worker protokol dan cocok dengan referensi
  Pure Go dalam `DefaultTolerance(OpMatMul, float32)`; cancel ctx
  mencapai handler yang hang dan connection tetap dapat dipakai
  sesudahnya. Perilaku per-paket yang sudah ter-cover sebelumnya
  (error terstruktur, chunking, cache lintas-tenant, pending limit,
  redaksi kredensial, aliasing decode) didokumentasikan sebagai
  bukti pendukung di audit T24.3/T24.6 dan tidak diduplikasi mentah
  di sini — suite ini membuktikan komposisinya.

## 2. Performa terpisah per fase (bukti acceptance)

Pengukuran pada host referensi Windows AMD64 (Ryzen 5 5600G, Go
1.27.4), loopback TCP, `-benchmem` selalu tercatat:

| Fase | Pengukuran | Hasil |
| --- | --- | --- |
| Cold start | Connect + panggilan pertama (`TestConformancePerfEvidence`, env `GOTORCH_POLYGLOT_PERF=1`) | ~1.1 ms |
| Handshake per connection | `BenchmarkConformanceHandshake` 50x | 334 µs/op, 13.1 KB/op, 130 allocs/op |
| Serialisasi 1 MiB | `BenchmarkEncodeTensors1MiB` 20x | 226 µs/op (4636 MB/s), 1.06 MB/op, 9 allocs/op |
| Deserialisasi 1 MiB | `BenchmarkDecodeTensors1MiB` 20x | 211 µs/op (4973 MB/s), 1.05 MB/op, 14 allocs/op |
| Transfer+eksekusi kecil (echo 12 B) | `BenchmarkConformanceEchoSmall` 50x | 99.8 µs/op, 9.5 KB/op, 92 allocs/op |
| Transfer besar (echo 1 MiB) | `BenchmarkConformanceEchoLarge` 50x | 5.27 ms/op, 13.2 MB/op, 158 allocs/op |
| Konkurensi | `BenchmarkConformanceConcurrentEcho` 50x (RunParallel) | 41.1 µs/op efektif, 10.5 KB/op |
| Latensi panggilan kecil | 200 panggilan echo berurutan | mean ~99 µs (batch 19.8ms); p95/p99 ~0.52/0.54 ms; p50 di bawah resolusi jam host sehingga tidak dilaporkan sebagai angka presisi |
| Eksekusi kernel (direct) | Benchmark direct T24.5 | 71–84 ms/op pada 512³ sebagai baseline |

Pembacaan jujur: biaya protokol didominasi copy — payload 1 MiB
mengalokasikan ~13 MB/op melintasi encode→chunk→assemble→decode→
handler→result→decode. Itu harga isolasi proses yang sekarang
terukur, bukan disembunyikan, dan alasan subset Rust hanya
dipertahankan pada ukuran kernel besar (T24.5). Tidak ada klaim
performa tanpa angka di atas dan tabel crossover T24.5 yang sudah
dikoreksi review.

## 3. Platform & matriks terbit

- **Go core**: `CGO_ENABLED=0 go build ./...` lulus untuk
  windows/amd64, linux/amd64, linux/arm64; eksekusi native terukur
  pada windows/amd64 (host ini). Eksekusi native Linux adalah gerbang
  CI (.github/workflows/ci.yml), bukan klaim dari host ini.
- **Rust worker**: hanya target terpasang `x86_64-pc-windows-msvc`
  yang dibangun dan diukur; platform lain dinyatakan belum
  dibangun/diukur di matriks publik — dukungan yang lebih sempit
  sesuai acceptance.
- **Matriks terbit** pada guide `POLYGLOT_INTEROPERABILITY.md`
  (producer/exporter, artefak, protokol, backend, runtime/platform)
  dengan pin versi persis yang diuji sesi ini, termasuk supersesi
  pin Python ke torch 2.15.0/safetensors 0.8.0(+numpy 2.4.6) dan
  penyelarasan pin benchmark.

## 4. Bukti verifikasi (2026-12-09, Windows AMD64, `main`)

- `go test ./src/polyglot/ -run Conformance -count=1 -v` — suite lulus
  (perf evidence di-skip tanpa env, seperti dimaksudkan).
- `GOTORCH_POLYGLOT_PERF=1 go test ./src/polyglot/ -run
  TestConformancePerfEvidence -count=1 -v` — cold start ~1.08ms,
  mean panggilan kecil ~99µs.
- `go test ./src/adapterproto/ -bench EncodeTensors|DecodeTensors
  -benchmem` dan `go test ./src/polyglot/ -bench Conformance
  -benchmem` — angka §2.
- `GOTORCH_RUST_ADAPTER_BIN=<release> go test ./src/compute/ -run
  RemoteBackend` — differential Rust 96×96 acak dalam toleransi.
- `go test ./... -count=1` — lulus exit 0; `go vet ./...` bersih;
  cross-build tiga platform (dari sesi review/T24.6, tidak ada
  perubahan portabilitas sejak itu selain test); `cargo test
  --release` worker Rust 3/3; verifier fixture Python lulus;
  `validate-docs.ps1` lulus.
- Race tetap tidak tersedia di host ini (linker race gagal
  sebagaimana dicatat di T24.3/T24.5) — gerbang CI Linux, dinyatakan
  sebagai batas bukan klaim.

## 5. Batas klaim & penutupan TASK_24

Setiap klaim interoperabilitas yang terbit sekarang menunjuk ke
bukti yang dapat direproduksi dari perintah di atas: conformance
per-komponen dan komposisi, parity numerik dalam toleransi
terdokumentasi, keamanan batas dari T24.6, dan performa end-to-end
termasuk semua overhead. Tidak ada adapter yang dipromosikan
berdasarkan kompilasi atau deklarasi kapabilitas semata: subset Rust
yang dipertahankan adalah satu-satunya dengan bukti benchmark
setelah biaya penuh, dan dukungan platformnya dinyatakan lebih
sempit. Dengan T24.7, seluruh Definition of Done di TASK_24 §5
terpenuhi pada bukti di audit T24.0–T24.7.
