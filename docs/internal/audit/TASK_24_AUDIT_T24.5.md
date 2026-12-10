# Audit T24.5 — Adapter Compute Rust Opsional (Bukti Benchmark & Keputusan Subset)

Tanggal: 2026-12-09. Scope: implementasi T24.5 (P28-006) di atas
protokol T24.3 (`TASK_24_AUDIT_T24.3.md`). Status tugas tetap di
`TASK.md` dan `TASK_24.md`.

## 1. Kontrak dulu, implementasi sesudahnya (urutan acceptance pertama)

Sebelum memilih implementasi Rust apa pun, kontrak adapter dinyatakan
terhadap dua model yang sudah ada:

- **Sisi Go: `compute.RemoteBackend`** (`src/compute/remote_backend.go`).
  Ia mengimplementasikan `compute.Backend` yang ada, dengan kind baru
  `BackendRemoteProcess`. Penambahan kind adalah keputusan yang
  ditunda sejak audit T24.0: enum `BackendKind` adalah himpunan
  tertutup dengan maksimum yang bergantung build tag, jadi kind baru
  dinyatakan di kedua berkas `max_backend_kind*.go`
  (non-GPU: `BackendBLAS+1`, GPU: `BackendGPU+1`), bukan dengan
  menumpang kind yang salah. Registry bawaan tidak pernah memilih
  backend ini secara diam-diam; aplikasi mendaftarkannya eksplisit.
- **Sisi worker: advertisement + negosiasi `src/polyglot`** (T24.1) dan
  wire `src/adapterproto` (T24.3). Backend hanya mendukung subset yang
  dinyatakan di kontrak: `tensor.matmul.f32` — rank-2, float32,
  contiguous, dimensi konsisten, dimensi nol diserahkan ke fallback.
  Di luar itu `Supports` false.

Urutan ini penting secara evidence: tidak ada kode Rust yang ditulis
sebelum sisi Go backend, fallback, dan differential harness ada, dan
tidak ada subset yang dipilih sebelum benchmark §2 mengukur biaya
transfer pada protokol yang sama dengan worker Go.

## 2. Bukti benchmark pemilihan subset

Pengukuran end-to-end (loopback TCP, termasuk framing, transfer
terchunk, verifikasi digest, dan kernel kedua sisi) pada host
Windows AMD64, AMD Ryzen 5 5600G, Go 1.27.4, rustc 1.100.1:

Perintah:

```powershell
$env:GOTORCH_RUST_ADAPTER_BIN = "<repo>/tools/rust-adapter-worker/target/release/gotorch-rust-adapter-worker.exe"
go test ./src/compute/ -run '^$' -bench 'MatMul(DirectReference|RemoteGoWorker|RemoteRustWorker)' -benchtime=20x -count=1
```

| Backend | n=128 | n=256 | n=512 |
| --- | --- | --- | --- |
| Direct Pure Go reference (`NewReferenceCPUBackend`) | 1.33 ms/op | 9.65 ms/op | 71.9 ms/op |
| Remote worker Go (test double, kernel ikj Go) | 2.11 ms/op | 15.9 ms/op | 100 ms/op |
| Remote worker Rust (ikj, release LTO) | 1.66 ms/op | 6.37 ms/op | 30.1 ms/op |

Pembacaan yang jujur dari angka ini:

- Worker Go remote menunjukkan overhead protokol murni: pada 512
  overhead transfer/framing/copy mendekati ~30 ms di atas kernel yang
  sebanding. Ukuran kecil (128) didominasi overhead di semua jalur
  remote.
- Worker Rust membalikkan overhead itu secara konsisten pada n=512
  (~2x end-to-end dari direct pada sampel berulang), karena kernel ikj
  Rust teroptimasi mengalahkan kernel referensi Go lebih besar daripada
  biaya transfer loopback 1–3 MiB. Pada n=256 keunggulan hanya marginal
  (median sampel ulang ~9.1ms vs ~9.8ms direct, dengan tumpang-tindih
  antar-sampel); angka sesi pertama 6.37ms ternyata outlier yang
  menguntungkan, dan koreksi ini dicatat pada review pasca-T24.5.
- Pada n=128 Rust remote masih lebih lambat dari direct. Karena itu
  subset yang dipertahankan dinyatakan sebagai *matmul f32 yang
  ukurannya cukup besar untuk diuntungkan*, dan dokumentasi publik
  menyatakan crossover ini. `Supports` tetap menyatakan kemampuan
  mengeksekusi dengan benar (kontrak `compute.Backend`), sedangkan
  kebijakan pemilihan ukuran adalah keputusan pendaftar registry —
  bukan gerbang diam-diam di backend.

Ini memenuhi syarat acceptance T24.5 dengan cara langsung: subset
terpilih adalah satu-satunya dengan bottleneck material terukur, dan
manfaatnya ditunjukkan **setelah** startup teramortisasi koneksi warm,
serialisasi, transfer, dan queueing loopback dihitung. Biaya startup
proses satu kali (spawn + handshake, orde puluhan milidetik termasuk
polling koneksi warm di harness) tidak termasuk dalam angka per-op
warm-connection dan dinyatakan apa adanya di README worker.

## 3. Worker Rust proses-terpisah (`tools/rust-adapter-worker`)

- **Std-only, tanpa crate dan tanpa FFI.** Implementasi SHA-256,
  ekstraksi field JSON minimal untuk header produksi Go sendiri, dan
  framing adapterproto ditulis langsung di `src/main.rs`. Tidak ada
  kode yang dimuat dari jaringan dan tidak ada perintah arbitrer:
  satu-satunya operasi yang dapat dieksekusi adalah
  `tensor.matmul.f32` dengan tensor f32 rank-2 contiguous.
- **Setup eksplisit.** `--listen <addr>` wajib; token wajib dari
  environment `GOTORCH_ADAPTER_TOKEN` (tanpa itu worker keluar kode 2
  sebelum bind). Versi tercatat di README dan advertisement
  (`implementation_version: 1.0.0`, crate `0.1.0`).
- **Resource & failure.** Satu thread per connection, panggilan
  sekuensial per connection; batas header 64 KiB / payload 64 MiB /
  chunk 1 MiB mencerminkan default Go; digest payload terverifikasi;
  frame salah urutan atau dimensi tidak konsisten dijawab error
  terstruktur lalu connection ditutup. Frame cancel di tengah
  komputasi sekuensial tidak dapat menyela — batasan yang dinyatakan
  di kode dan README, bukan perilaku diam-diam. Kegagalan proses sama
  sekali tidak merusak hasil Go: client memperlakukannya sebagai
  transport failure dan fallback menjalankan referensi.
- **Differential.** `cargo test --release` (3 test: vektor SHA-256,
  matmul dikenal, ekstraksi JSON) lulus, dan
  `TestRemoteBackendRustWorkerDifferential` (opt-in lewat
  `GOTORCH_RUST_ADAPTER_BIN`, di-skip tanpanya) membandingkan hasil
  Rust proses sungguhan terhadap referensi Pure Go di bawah
  `compute.DefaultTolerance(OpMatMul, float32)`.

## 4. Fallback sebagai bagian kontrak, bukan tambalan

`RemoteBackend` menerima fallback opsional saat konstruksi. Semantik
yang teruji: worker tidak ada (dial gagal), worker menolak panggilan
(handler error), dan — melalui kontrak transport yang sama — crash/
incompatibility, semuanya jatuh ke `fallback.Execute` bila fallback
`Supports` spesifikasi yang sama. Penulisan ke storage output hanya
terjadi setelah payload hasil diterima utuh dan divalidasi terhadap
metadata output yang diharapkan, sehingga output tidak pernah
ditinggalkan setengah tertulis oleh kegagalan remote. Tanpa fallback,
error remote dikembalikan apa adanya dan output tidak tersentuh
(terbukti di test). Jalur lokal bawaan (registry default) tidak
berubah sama sekali: tidak ada modifikasi pada pemilihan backend
default, dan build tanpa biner Rust atau tanpa registrasi eksplisit
perilakunya identik dengan sebelum T24.5.

FFI in-process tetap **tidak** dikerjakan: tidak ada eksperimennya
bahkan sebagai kode mati. Jalur itu menuntut ADR tersendiri soal
ABI/lifetime/portabilitas (ADR-0016 butir 4) dan bukti bahwa proses
terpisah menjadi hambatan — bukti benchmark di atas menunjukkan
sebaliknya pada ukuran yang diuntungkan.

## 5. Bukti verifikasi (2026-12-09, Windows AMD64, `main`)

- `cargo test --release --manifest-path tools/rust-adapter-worker/Cargo.toml`
  — 3 test lulus, exit 0. `cargo build --release` — lulus tanpa
  dependensi (hanya `target/` lokal, di-gitignore).
- `GOTORCH_RUST_ADAPTER_BIN=<release binary> go test ./src/compute/ -run RemoteBackend`
  — differential Rust sungguhan dan seluruh test backend remote lulus.
  Tanpa env var, test Rust di-skip dan test Go-worker tetap lulus —
  jalur wajib tidak bergantung toolchain Rust.
- Benchmark §2 (20x) — tabel di atas apa adanya dari output sesi ini.
- `go test ./... -count=1` — suite penuh lulus (exit 0);
  `go vet ./...` bersih; `gofmt` bersih; berkas sumber Go baru
  < 395 baris.
- Build tag kind: `go build -tags gotorch_gpu ./src/compute/` dan
  `-tags gotorch_blas` — keduanya lulus, membuktikan kedua definisi
  `BackendRemoteProcess` konsisten.
- Cross-build `CGO_ENABLED=0` linux/arm64 + windows/amd64 untuk
  `adapterproto`/`polyglot` — lulus (dari T24.3; tidak ada perubahan
  portabilitas baru di T24.5 selain std Rust yang juga lintas
  platform secara inheren, tetapi biner yang diukur hanya host ini).
- `validate-docs.ps1` — lulus.
- Race tidak dijalankan (host tanpa kompiler C yang layak untuk race;
  gerbang tetap CI Linux).

## 6. Batas klaim

T24.5 membuktikan satu subset terbatas (matmul f32 rank-2 pada ukuran
yang diuntungkan) memiliki worker Rust proses-terpisah dengan manfaat
end-to-end terukur, differential parity, dan fallback aman. Ia tidak
membuktikan: manfaat pada ukuran kecil (terukur sebaliknya), operator
lain apa pun, arsitektur selain amd64 untuk biner Rust, perilaku
multi-connection dari satu proses Rust di luar thread-per-connection
yang sederhana, conformance lintas bahasa penuh (T24.7), atau
kepemilikan payload lintas proses penuh (T24.6). Klaim performa hanya
berlaku untuk host/pin yang tercatat dan kombinasi versi pada tabel
§2.
