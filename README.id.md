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
  <a href="https://gotorch.adhitiad.my.id/">
    <img src="https://img.shields.io/badge/Website-gotorch.adhitiad.my.id-00C7B7?logo=netlify&logoColor=white" alt="Situs dokumentasi GoTorch" />
  </a>
</p>

<p align="center">
  <a href="https://github.com/adhitiad/gotorch">
    <img src="https://shell-pet.vercel.app/api/pet/adhitiad/gotorch.svg?layout=wide&theme=dark" alt="shell-pet badge for adhitiad/gotorch" />
  </a>
</p>

<p align="center">
  <img src="https://img.shields.io/github/stars/adhitiad/gotorch?style=social" alt="GitHub Repo stars" />
  <img src="https://img.shields.io/github/forks/adhitiad/gotorch?style=social" alt="GitHub forks" />
  <img src="https://img.shields.io/github/watchers/adhitiad/gotorch?style=social" alt="GitHub watchers" />
  <img alt="GitHub Downloads (all assets, all releases)" src="https://img.shields.io/github/downloads/adhitiad/gotorch/total" />
</p>

---

**Ingin menjalankan model AI dari Go tanpa toolchain CGo, Python, atau CUDA?** GoTorch adalah framework deep learning Go-native yang CPU-first: tensor, diferensiasi otomatis, jaringan saraf, pelatihan, inferensi, kompilasi, kuantisasi, interoperabilitas model, dan kontrak komputasi terdistributed dalam satu modul Go.

**Pembeda utamanya: inferensi CPU zero-CGo untuk subset GGUF/ONNX yang terdokumentasi.** Build default diverifikasi dengan `CGO_ENABLED=0`; CGo hanya diperlukan untuk `go test -race` dan jalur OpenBLAS opsional. GGUF Qwen2.5-0.5B-Instruct Q4_0 yang ter-pin (Anda menyediakan berkasnya; tidak didistribusikan ulang) dimuat, ditokenisasi, di-prefill, didekode, dan ditutup sepenuhnya di Pure Go, dengan paritas token greedy terhadap referensi Ollama/llama.cpp ter-pin pada prompt dan toleransi yang terdokumentasi. Subsetnya sengaja dibatasi: baca [known limitations](docs/public/guides/KNOWN_LIMITATIONS.md) dan [performance baselines](docs/public/guides/PERFORMANCE_BASELINES.md) sebelum memperlakukan GoTorch sebagai runtime umum.

**Situs dokumentasi:** [gotorch.adhitiad.my.id](https://gotorch.adhitiad.my.id/) — baca API reference, panduan, halaman penggunaan multibahasa, dan keputusan arsitektur secara daring.

> **Status:** v0.2.7. Inti adalah CPU-first. Paket accelerator (GPU, TPU, NPU) bersifat opsional dan eksperimental; kehadirannya **tidak** berarti eksekusi perangkat fisik didukung.

## Sekilas

| Area                        | Stack GoTorch                                                                                      |
| --------------------------- | -------------------------------------------------------------------------------------------------- |
| **Bahasa**                  | [Go 1.27](https://go.dev/dl/)                                                                      |
| **Core compute**            | Pure Go reference kernels (portabel, wajib)                                                        |
| **Akselerasi CPU opsional** | SIMD eksperimental; OpenBLAS adapter melalui build tag                                             |
| **Framework**               | Tensor, autograd, neural network, optimizer, data, training, inferensi                             |
| **Eksekusi**                | Graph compiler, runtime, scheduler, manajemen memori, profiler                                     |
| **Interoperabilitas**       | Kuantisasi, format model, ekstensi, artefak Python hasil eksternal, worker komputasi Rust opsional |
| **Platform**                | Windows AMD64 dan Linux AMD64 (utama), Linux ARM64 (kompatibilitas)                                |
| **Module**                  | [`github.com/adhitiad/gotorch`](https://pkg.go.dev/github.com/adhitiad/gotorch)                    |
| **Situs web**               | [gotorch.adhitiad.my.id](https://gotorch.adhitiad.my.id/) — portal dokumentasi daring                 |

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

> **Pemeriksaan terakhir:** 12 Desember 2026. Versi modul saat ini `v0.2.7`. [Go CI run 48741479604](https://github.com/adhitiad/gotorch/actions/runs/48741479604) dan [Documentation validation 48741479750](https://github.com/adhitiad/gotorch/actions/runs/48741479750) lulus pada commit `c58eaf0` (matriks uji native Windows/Linux AMD64/Linux ARM64). API compatibility gate dilewati pada push (hanya PR); kualifikasi end-to-end, validasi kompetitif, dan status platform untuk subset kemampuan TASK_32–TASK_36 tercatat di [TASK_37.md](docs/internal/planning/TASK_37.md) dan catatan auditnya.

### Status verifikasi

Stabilisasi rilis dilacak pada checklist kanonis [TASK_25.md](docs/internal/planning/TASK_25.md). T25.0–T25.8 telah diverifikasi melalui rilis ini, mengikuti candidate teraudit `v0.2.7-rc.1` dan review kesiapan lintas platform final; deskripsi About GitHub telah diperbarui dan dibaca balik. README ini tidak menyimpan salinan checklist agar status tidak bercabang.

### Keterbatasan kemampuan sistem

**Komputasi dan perangkat keras**

- [ ] **GPU:** backend opsional saat ini merupakan implementasi referensi berbasis host memory. Kernel belum dieksekusi pada GPU fisik; akselerasi CUDA, ROCm, Metal, dan DirectML belum disediakan oleh core.
- [ ] **TPU / NPU:** adapter hanya menyediakan kontrak referensi/placement. Belum ada eksekusi kernel pada perangkat TPU atau NPU fisik.
- [ ] **SIMD:** masih eksperimental dan opt-in melalui `GOEXPERIMENT=simd`. Jalur terdokumentasi terbatas pada operasi biner add/subtract/multiply/divide untuk data contiguous `float32`/`float64`, operasi unary neg/relu/exp/log, reduksi sum/mean, dan matmul rank-2; operasi atau layout lain memakai jalur scalar reference.
- [ ] **OpenBLAS:** opsional dan membutuhkan library native yang dikonfigurasi. Akselerasi CBLAS terbatas pada matrix multiplication rank-2; cakupan LAPACK terbatas pada operasi dense solve, Cholesky, dan least-squares yang didokumentasikan. OpenBLAS bukan akselerator umum untuk semua operasi tensor.

**Model dan interoperabilitas framework**

- [ ] **ONNX:** hanya subset IR/opset dan operator yang dinyatakan dalam matriks dukungan yang tersedia. Graph control-flow, custom domain, dynamic-shape, string tensor, dan operator kuantisasi yang tidak terdaftar akan ditolak.
- [ ] **GGUF:** dukungan dibatasi pada versi, tipe tensor, serta subset `llama`, `mistral`, dan `qwen2` yang didokumentasikan. Di antara tipe K-quant hanya Q6_K yang dapat didekode (decoder referensi Pure Go plus eksekusi packed langsung opt-in, TASK_36); tensor BF16 terdekode ke float32 pada jalur referensi (TASK_39, hanya dekode penyimpanan — bukan target packed/compute); keluarga K-quant dan IQ lain hanya terdaftar untuk keperluan ukuran blok dan belum dapat didekode. Generation memakai incremental KV-state forward dengan fallback full-recompute eksplisit untuk model kustom, dan belum ada kernel paged-attention; batch dijalankan berurutan secara default; parity menyeluruh dengan framework eksternal belum diklaim.
- [ ] **Checkpoint terkuantisasi:** GPTQ, AWQ, dan EXL2 memiliki komponen dequantization terbatas, tetapi belum ada klaim bahwa seluruh jalur eksekusi quantized checkpoint sudah lengkap.
- [ ] **Hugging Face config:** parsing metadata, resolusi plan, dan perakitan decoder-only dari Safetensors dibatasi pada layout `llama`/`mistral`/`qwen2` yang dinyatakan; satu checkpoint SmolLM2 ter-pin dikualifikasi secara lokal (env-gated), termasuk tier SFT dan LoRA terbatas untuk checkpoint tersebut, dan tidak ada klaim dukungan checkpoint, tokenizer, atau generation di luar subset terdokumentasi. Parsing config saja tetap tidak membuktikan eksekusi.
- [ ] **Kontrak artefak:** manifest artefak/tensor bersama dan adapter registry tersedia dengan tujuh adapter bawaan — SafeTensors (berkas tunggal dan shard terindeks), GGUF, native, dan ONNX (adapter tipis TASK_38 di atas parser yang sudah ada), ditambah adapter penyimpanan NPY, NPZ, dan raw-manifest (TASK_39) — semuanya experimental; registrasi saja bukan klaim dukungan di luar subset terdokumentasi masing-masing adapter, dan ONNX tetap hanya embedded-graph pada lapisan adapter.
- [ ] **PyTorch dan format checkpoint lain:** GoTorch bukan pengganti drop-in API Python `torch.*`. Core tidak menyertakan embedded Python atau runtime LibTorch, dan berkas `.pt`, `.pth`, `.bin`, serta `.ckpt` tidak pernah dimuat langsung — sufiks tidak pernah mengidentifikasi format. Checkpoint terpercaya dimigrasikan melalui konverter eksternal ter-pin yang dipanggil operator di `tools/*-checkpoint-converter/` (PyTorch, TensorFlow, JAX/Flax-Orbax, dan MLX), yang menghasilkan satu artefak SafeTensors plus catatan konversi ketat yang divalidasi Go tanpa framework sumber; lihat matriks dukungan per-produsen, perintah persis, dan peringatan kepercayaan di [MODEL_INTEROP.md](docs/public/guides/MODEL_INTEROP.md). Runtime framework adalah toolchain eksternal opsional, bukan dependency runtime, dan parity forward model setelah konversi tetap menjadi gerbang TASK_43.
- [ ] **Rust:** worker merupakan adapter proses opsional untuk subset operasi yang dinyatakan, bukan rewrite framework dalam Rust dan bukan dependency wajib. Verifikasi native worker dan conformance end-to-end `float64` tercakup oleh TASK_25 T25.7 dan CI job-nya; baseline CPU Pure Go tidak bergantung pada worker.

**Runtime, distributed execution, dan memory**

- [ ] CollectiveEngine lokal yang disertakan merupakan simulasi deterministik single-process, sedangkan NetworkCollectiveEngine menjalankan kolektif nyata melalui Transport (teruji multi-process melalui TCP loopback). Ordering multi-host, retry/recovery pada level deployment, dan perilaku multi-host production masih membutuhkan integrasi serta verifikasi pada level deployment di host fisik independen (TASK_31).
- [ ] API distributed tidak otomatis membentuk cluster produksi. Aplikasi wajib menyediakan transport, keanggotaan worker, autentikasi, dan kebijakan operasional; authenticator no-op dan transport in-memory hanya untuk test, bukan keamanan produksi.
- [ ] Extension dan workflow tool yang berjalan in-process bukan OS sandbox. Keduanya berjalan dengan hak akses proses pemanggil kecuali aplikasi menyediakan isolasi eksternal.
- [ ] Mapped storage dan materialization cache sudah memiliki dukungan lifecycle/budget, tetapi eviction belum terhubung langsung ke lifecycle generation KV-cache. Sebagian alokasi sementara aritmetika autograd dan akumulasi gradien belum dihitung dalam activation budget.
- [ ] Lifecycle/ownership executor ONNX sudah dikeraskan dan terqualifikasi regresi (**T25.5**: value store per-run, output retained milik pemanggil, `Close` terminal yang idempoten). Batched ONNX MatMul fallback secara eksplisit ke reference backend Pure Go, dihitung lewat `FallbackCount()`, bila backend pemanggil tidak mendukung invocation (**T25.6**); jalur SIMD/OpenBLAS tetap rank-2 saja dan tidak pernah fallback diam-diam.

### Rencana stabilisasi rilis

Lihat [checklist stabilisasi rilis kanonis TASK_25](docs/internal/planning/TASK_25.md) untuk setiap gerbang rilis, bukti verifikasi, dan batas kemampuan yang masih terbuka.

---

## Memulai (Quick start)

Membutuhkan Go 1.27. Tidak perlu toolchain GCC, Python, atau CUDA untuk build default.

Jalankan contoh model end-to-end paling kecil (MLP; tanpa berkas model, tokenizer, atau checkpoint):

```bash
go run ./cmd/inference
```

Jalankan contoh inference session (worker pool terbatas, submit, statistik):

```bash
go run ./cmd/examples inference
```

Pakai GoTorch sebagai modul (kebijakan kompatibilitas pre-1.0 v0.x berlaku):

```bash
go get github.com/adhitiad/gotorch@v0.2.7
```

Periksa mesin Anda, dan periksa metadata GGUF bila sudah punya berkasnya:

```bash
go run ./cmd/gotorch env
go run ./cmd/gotorch --format=json convert --gguf ./model.gguf
```

Inferensi model nyata membutuhkan checkpoint yang didukung; checkpoint kualifikasi ter-pin tidak didistribusikan ulang. Lihat semua contoh dengan `go run ./cmd/examples help`.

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
| Linux AMD64   | Utama (production primary) |
| Linux ARM64   | Kompatibilitas             |

Lihat [platform support policy](docs/public/guides/PLATFORMS.md) untuk detail validasi.

## Dokumentasi

| Dokumen                                                                      | Deskripsi                          |
| ---------------------------------------------------------------------------- | ---------------------------------- |
| [GoTorch Docs (situs web)](https://gotorch.adhitiad.my.id/)                    | Portal dokumentasi daring          |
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
- [Dukung maintainer di BagiBagi](https://bagibagi.co/adhitiad)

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