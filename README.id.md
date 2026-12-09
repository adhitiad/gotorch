# GoTorch

<p align="center">
  <strong>Framework Go-native untuk deep learning dan komputasi numerik.</strong><br/>
  CPU-first by design, dengan Pure Go sebagai baseline portabilitas yang andal.
</p>

<p align="center">
  <a href="https://github.com/adhitiad/gotorch/actions/workflows/ci.yml">
    <img src="https://github.com/adhitiad/gotorch/actions/workflows/ci.yml/badge.svg?branch=main" alt="Go CI" />
  </a>
  <img src="https://img.shields.io/badge/Go-1.27-00ADD8?logo=go&logoColor=white" alt="Go 1.27" />
  <img src="https://img.shields.io/badge/Platforms-Windows%20%7C%20Linux-0078D4?logo=linux&logoColor=white" alt="Windows AMD64 and Linux AMD64/ARM64" />
  <a href="LICENSE">
    <img src="https://img.shields.io/github/license/adhitiad/gotorch?color=blue" alt="MIT License" />
  </a>
</p>

---

GoTorch menghadirkan tensor, otomatisasi diferensiasi, jaringan saraf, pelatihan, inferensi, kompilasi, kuantisasi, interoperabilitas model, dan kontrak komputasi terdistributed ke dalam Go — semua tanpa memerlukan Python, CGo, CUDA, DirectML, atau vendor accelerator SDK di inti.

> **Status:** v0.2.5. Inti adalah CPU-first. Paket accelerator (GPU, TPU, NPU) bersifat opsional dan eksperimental; kehadirannya **tidak** berarti eksekusi perangkat fisik didukung.

## Sekilas

| Area                        | Stack GoTorch                                                                                      |
| --------------------------- | -------------------------------------------------------------------------------------------------- |
| **Bahasa**                  | [Go 1.27](https://go.dev/dl/)                                                                      |
| **Core compute**            | Pure Go reference kernels (portabel, wajib)                                                        |
| **Akselerasi CPU opsional** | SIMD eksperimental; OpenBLAS adapter melalui build tag                                             |
| **Framework**               | Tensor, autograd, neural network, optimizer, data, training, inferensi                             |
| **Eksekusi**                | Graph compiler, runtime, scheduler, manajemen memori, profiler                                     |
| **Interoperabilitas**       | Kuantisasi, format model, ekstensi, artefak Python hasil eksternal, worker komputasi Rust opsional |
| **Platform**                | Windows AMD64 (utama), Linux AMD64 dan Linux ARM64 (kompatibilitas)                                |
| **Module**                  | [`github.com/adhitiad/gotorch`](https://pkg.go.dev/github.com/adhitiad/gotorch)                    |

## Status backend komputasi dan akselerator

| Backend               | Status                                                                                                                            |
| --------------------- | --------------------------------------------------------------------------------------------------------------------------------- |
| Pure Go CPU           | Referensi dan jalur portabilitas yang didukung                                                                                    |
| SIMD                  | Eksperimental, opt-in, terbatas pada operasi yang didokumentasikan                                                                |
| OpenBLAS              | Adapter build-tag opsional untuk subset perkalian matriks yang didokumentasikan                                                   |
| GPU                   | Jalur referensi host-memory; **tidak** mengeksekusi pada GPU fisik                                                                |
| TPU / NPU             | Kontrak adapter dan placement; **tidak ada** eksekusi kernel fisik                                                                |
| Remote process worker | Backend `adapterproto` opsional (worker Go atau Rust); manfaat terukur hanya untuk matmul f32/f64 besar, Pure Go sebagai fallback |

Operasi tensor lokal biasa di GoTorch **tidak memerlukan akses jaringan**. API terdistributed membutuhkan aplikasi menyediakan transport dan keanggotaan; lihat [known limitations](docs/public/guides/KNOWN_LIMITATIONS.md) sebelum mengandalkan fitur ini.

## Status sistem terkini dan keterbatasan yang diketahui

> **Pemeriksaan terakhir:** 9 Desember 2026. Baseline repository sebelum pembaruan dokumentasi ini: `main` pada commit `5b45e59`. [Go CI run #319](https://github.com/adhitiad/gotorch/actions/runs/48252365286) dan [run #320](https://github.com/adhitiad/gotorch/actions/runs/48252706204) selesai dengan sukses; job native Windows AMD64, Linux AMD64, dan Linux ARM64 lulus. API compatibility gate dilewati pada kedua run. Documentation validation #206 menemukan file audit T19.0 yang hilang dan diperbaiki dalam pembaruan ini.

### Status verifikasi

- [x] **T25.0 — Dispatch:** regression test lulus di Linux AMD64 dan Linux ARM64.
- [x] **T25.1 — Python fixture:** tokenizer memakai newline LF canonical, berukuran 226 byte, dan SHA-256 sama dengan manifest serta metadata tokenizer. `.gitattributes`, exporter LF eksplisit, dan regression test CRLF menjaga byte artefak konsisten di Windows dan Linux.
- [x] **T25.2 — Windows formatting dan release verification:** formatter berbasis batch menggantikan pemanggilan `gofmt` seluruh file sekaligus yang sebelumnya gagal dengan `Argument list too long`. Native CI menjalankan skrip release-verification bersama pada Windows AMD64, Linux AMD64, dan Linux ARM64. Go CI run #319 dan #320 lulus pada matriks native setelah test admission dibuat deterministik.
- [ ] **T25.3 — Dokumentasi, bukti audit, dan sinkronisasi roadmap:** bukti audit registry yang hilang dan audit polyglot konsolidasi sedang ditambahkan; batas dukungan arsitektur dan referensi roadmap usang sedang diperbaiki. Tugas induk tetap terbuka sampai validator dokumentasi dan sinkronisasi roadmap yang tersisa lulus.
- [x] **Verifikasi ulang CI:** run #319 dan #320 telah selesai dan berhasil. API compatibility gate dilewati; seluruh job native platform, SIMD, accelerator contract, dan OpenBLAS berhasil.
- [ ] CI yang lulus tidak otomatis menjadikan semua backend eksperimental atau format model siap produksi. Periksa batas kemampuan dan matriks kompatibilitas publik sebelum deployment.

### Keterbatasan kemampuan sistem

**Komputasi dan perangkat keras**

- [ ] **GPU:** backend opsional saat ini merupakan implementasi referensi berbasis host memory. Kernel belum dieksekusi pada GPU fisik; akselerasi CUDA, ROCm, Metal, dan DirectML belum disediakan oleh core.
- [ ] **TPU / NPU:** adapter hanya menyediakan kontrak referensi/placement. Belum ada eksekusi kernel pada perangkat TPU atau NPU fisik.
- [ ] **SIMD:** masih eksperimental dan opt-in melalui `GOEXPERIMENT=simd`. Jalur terdokumentasi terbatas pada operasi add, subtract, dan multiply untuk data contiguous `float32`/`float64`; operasi atau layout lain memakai jalur scalar reference.
- [ ] **OpenBLAS:** opsional dan membutuhkan library native yang dikonfigurasi. Akselerasi CBLAS terbatas pada matrix multiplication rank-2; cakupan LAPACK terbatas pada operasi dense solve, Cholesky, dan least-squares yang didokumentasikan. OpenBLAS bukan akselerator umum untuk semua operasi tensor.

**Model dan interoperabilitas framework**

- [ ] **ONNX:** hanya subset IR/opset dan operator yang dinyatakan dalam matriks dukungan yang tersedia. Graph control-flow, custom domain, dynamic-shape, string tensor, dan operator kuantisasi yang tidak terdaftar akan ditolak.
- [ ] **GGUF:** dukungan dibatasi pada versi, tipe tensor, serta subset `llama`, `mistral`, dan `qwen2` yang didokumentasikan. Keluarga tensor K-quant/IQ belum dapat didekode; generation memakai full recomputation, belum incremental KV-cache layout; batch dijalankan berurutan; parity dengan framework eksternal belum diklaim.
- [ ] **Checkpoint terkuantisasi:** GPTQ, AWQ, dan EXL2 memiliki komponen dequantization terbatas, tetapi belum ada klaim bahwa seluruh jalur eksekusi quantized checkpoint sudah lengkap.
- [ ] **Hugging Face config:** parsing metadata tidak otomatis memuat weights, menyusun model, atau menjalankan text generation.
- [ ] **PyTorch:** GoTorch bukan pengganti drop-in API Python `torch.*`. Core tidak menyertakan embedded Python atau runtime LibTorch; `.pt`, `.ckpt`, dan `pytorch_model.bin` tidak didukung oleh jalur impor yang didokumentasikan. Python adalah toolchain eksternal opsional untuk authoring/training/export, bukan dependency runtime.
- [ ] **Rust:** worker merupakan adapter proses opsional untuk subset operasi yang dinyatakan, bukan rewrite framework dalam Rust dan bukan dependency wajib. Verifikasi native worker dan conformance end-to-end `float64` masih menjadi pekerjaan stabilisasi rilis.

**Runtime, distributed execution, dan memory**

- [ ] Collective engine yang disertakan merupakan simulasi deterministik single-process. Ordering multi-process, retry, recovery, dan perilaku multi-host production masih membutuhkan integrasi serta verifikasi pada level deployment.
- [ ] API distributed tidak otomatis membentuk cluster produksi. Aplikasi wajib menyediakan transport, keanggotaan worker, autentikasi, dan kebijakan operasional; authenticator no-op dan transport in-memory hanya untuk test, bukan keamanan produksi.
- [ ] Extension dan workflow tool yang berjalan in-process bukan OS sandbox. Keduanya berjalan dengan hak akses proses pemanggil kecuali aplikasi menyediakan isolasi eksternal.
- [ ] Mapped storage dan materialization cache sudah memiliki dukungan lifecycle/budget, tetapi eviction belum terhubung langsung ke lifecycle generation KV-cache. Sebagian alokasi sementara aritmetika autograd dan akumulasi gradien belum dihitung dalam activation budget.
- [ ] Ownership output ONNX executor serta lifecycle repeated `Run`/`Close` masih membutuhkan regression qualification (**T25.5**). Batched ONNX MatMul saat ini bergantung pada reference backend; jalur SIMD/OpenBLAS hanya rank-2 dan executor tidak melakukan fallback otomatis (**T25.6**).

### Checklist stabilisasi rilis (TASK_25)

- [x] **T25.0** — Semantik dispatch test dan regression coverage.
- [x] **T25.1** — Python fixture, manifest, digest, dan runtime compatibility.
- [x] **T25.2** — Windows `gofmt` dan native release verification.
- [ ] **T25.3** — Tautan dokumentasi, bukti audit, dan sinkronisasi roadmap.
- [ ] **T25.4** — SemVer, integritas tag, dan release pipeline.
- [ ] **T25.5** — Ownership ONNX executor dan lifecycle repeated-run.
- [ ] **T25.6** — Kompatibilitas backend dan fallback batched MatMul.
- [ ] **T25.7** — Verifikasi native Rust worker dan conformance `float64`.
- [ ] **T25.8** — Final review kesiapan rilis lintas-platform.

Kotak yang dicentang berarti item memiliki bukti pada cakupan yang disebutkan; bukan berarti kemampuan terkait lainnya atau seluruh gerbang rilis sudah lulus. Periksa [Known limitations](docs/public/guides/KNOWN_LIMITATIONS.md), [API stability](docs/public/guides/API_STABILITY.md), [Go CI run #319](https://github.com/adhitiad/gotorch/actions/runs/48252365286), dan [run #320](https://github.com/adhitiad/gotorch/actions/runs/48252706204).
---

## Memulai (Quick start)

Pasang rilis modul saat ini (mengikuti kebijakan kompatibilitas pre-1.0 untuk v0.x):

```bash
go get github.com/adhitiad/gotorch@v0.2.5
```

Jalankan contoh inferensi:

```bash
go run ./cmd/examples inference
```

Lihat contoh yang tersedia:

```bash
go run ./cmd/examples help
```

## Toolchain

| Alat                  | Keterangan                                                                                                                                                                                                                                                                                     |
| --------------------- | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| [Go](https://go.dev/) | Go 1.27 diperlukan (lihat `go.mod`); unduh di [go.dev/dl](https://go.dev/dl/)                                                                                                                                                                                                                  |
| GCC                   | **Tidak diperlukan** untuk build default atau suite tes biasa (diverifikasi dengan `CGO_ENABLED=0`). Hanya diperlukan untuk `go test -race` karena race runtime dibangun melalui CGo (`CGO_ENABLED=1` plus `CC` yang berfungsi). Tanpa GCC, lewati race runs; semua yang lain tetap berfungsi. |

**Windows (platform utama):** install [WinLibs MinGW-w64](https://winlibs.com/) (build UCRT):

```powershell
winget install BrechtSanders.WinLibs.POSIX.UCRT
```

**Linux:** `sudo apt install gcc` (Debian/Ubuntu) atau `sudo dnf install gcc` (Fedora/RHEL).

Verifikasi:

```powershell
gcc --version
go env CC CGO_ENABLED
$env:CC = 'gcc'
go test -race ./...
```

Catatan Windows: jika `go env CC` menunjukkan `zig cc -target x86_64-windows-gnu`, race builds dapat gagal pada waktu link (`unable to find dynamic system library "synchronization"`). Ganti per-shell dengan `$env:CC = 'gcc'`, atau teruskan dengan `go env -w CC=gcc`. Tanpa GCC, suite non-race tetap berjalan dengan `CGO_ENABLED=0 go test ./...`.

## Dukungan platform

| Platform      | Peran                      |
| ------------- | -------------------------- |
| Windows AMD64 | Utama (production primary) |
| Linux AMD64   | Kompatibilitas             |
| Linux ARM64   | Kompatibilitas             |

Lihat [platform support policy](docs/public/guides/PLATFORMS.md) untuk detail validasi.

## Dokumentasi

| Dokumen                                                                      | Deskripsi                          |
| ---------------------------------------------------------------------------- | ---------------------------------- |
| [Documentation index](docs/public/README.md)                                 | Indeks dokumentasi publik          |
| [Progressive tutorials](docs/public/guides/PROGRESSIVE_TUTORIALS.md)         | Tutorial bertahap                  |
| [Architecture](docs/public/guides/ARCHITECTURE.md)                           | Arsitektur sistem                  |
| [CPU compute](docs/public/guides/CPU_COMPUTE.md)                             | Komputasi CPU, SIMD, OpenBLAS      |
| [Polyglot interoperability](docs/public/guides/POLYGLOT_INTEROPERABILITY.md) | Interoperabilitas multi-bahasa     |
| [Memory model](docs/public/guides/MEMORY_MODEL.md)                           | Model memori                       |
| [API stability and versioning](docs/public/guides/API_STABILITY.md)          | Kebijakan stabilitas API dan versi |
| [Known limitations](docs/public/guides/KNOWN_LIMITATIONS.md)                 | Keterbatasan yang diketahui        |
| [Contributing](CONTRIBUTING.md)                                              | Panduan kontribusi                 |
| [Changelog](CHANGELOG.md)                                                    | Catatan rilis                      |

## English / Bahasa Inggris

Lihat [README.md](README.md) untuk versi bahasa Inggris dari dokumen ini.

## Dukung GoTorch

GoTorch adalah proyek open source. Kontribusi membantu mengembangkan, memelihara, mendokumentasikan, dan menguji framework ini.

<p align="center">
  <img src="docs/assets/qr.png" alt="Saweria donation QR code for GoTorch" width="240" />
</p>

- [Lihat papan pendukung Saweria](https://saweria.co/widgets/leaderboard?streamKey=bccc29dd250a2a87b07f092a1eb90e4e)

Dukung GoTorch melalui Trakteer:

<p align="center">
  <a href="https://trakteer.id/dhitiaD/tip" target="_blank">
    <img src="https://edge-cdn.trakteer.id/images/embed/trbtn-red-1.png?v=14-05-2025" height="40" alt="Support GoTorch on Trakteer" />
  </a>
</p>

## Versioning

GoTorch mengikuti [Semantic Versioning](docs/public/guides/API_STABILITY.md) untuk API yang diekspor dan didukung. Perubahan breaking memerlukan versi major baru; lihat [migration notes](docs/public/guides/MIGRATION.md) saat upgrade.

<p align="center">
  <sub>Built with Go · Designed for portable AI computing</sub>
</p>
