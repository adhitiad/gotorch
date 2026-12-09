# GoTorch

<p align="center">
  <strong>A Go-native framework for deep learning and numerical computing.</strong><br/>
  CPU-first by design, with Pure Go as the portable correctness baseline.
</p>

<p align="center">
  <a href="https://github.com/adhitiad/gotorch/actions/workflows/ci.yml">
    <img src="https://github.com/adhitiad/gotorch/actions/workflows/ci.yml/badge.svg?branch=main" alt="Go CI" />
  </a>
  <img src="https://img.shields.io/badge/Go-1.27.4-00ADD8?logo=go&logoColor=white" alt="Go 1.27.4" />
  <img src="https://img.shields.io/badge/Platforms-Windows%20%7C%20Linux-0078D4?logo=linux&logoColor=white" alt="Windows AMD64 and Linux AMD64/ARM64" />
  <a href="LICENSE">
    <img src="https://img.shields.io/github/license/adhitiad/gotorch?color=blue" alt="MIT License" />
  </a>
</p>

---

GoTorch brings tensors, automatic differentiation, neural networks, training, inference, compilation, quantization, model interoperability, and distributed-computing contracts to Go — all without requiring Python, CGo, CUDA, DirectML, or a vendor accelerator SDK in the core.

> **Status:** v0.2.5. The core is CPU-first. Accelerator packages (GPU, TPU, NPU) are optional and experimental; their presence does **not** mean physical device execution is supported.

## Apa yang tersedia (At a glance)

| Area | GoTorch stack |
|------|---------------|
| **Bahasa** | [Go 1.27.4](https://go.dev/dl/) |
| **Core compute** | Pure Go reference kernels (portable, wajib) |
| **Akselerasi CPU opsional** | SIMD eksperimental; OpenBLAS adapter melalui build tag |
| **Framework** | Tensor, autograd, neural network, optimizer, data, training, inferensi |
| **Eksekusi** | Graph compiler, runtime, scheduler, manajemen memori, profiler |
| **Interoperabilitas** | Kuantisasi, format model, ekstensi, artefak Python hasil eksternal, worker komputasi Rust opsional |
| **Platform** | Windows AMD64 (utama), Linux AMD64 dan Linux ARM64 (kompatibilitas) |
| **Module** | [`github.com/adhitiad/gotorch`](https://pkg.go.dev/github.com/adhitiad/gotorch) |

## Status backend komputasi dan akselerator

| Backend | Status |
|---------|--------|
| Pure Go CPU | Referensi dan jalur portabilitas yang didukung |
| SIMD | Eksperimental, opt-in, terbatas pada operasi yang didokumentasikan |
| OpenBLAS | Adapter build-tag opsional untuk subset perkalian matriks yang didokumentasikan |
| GPU | Jalur referensi host-memory; **tidak** mengeksekusi pada GPU fisik |
| TPU / NPU | Kontrak adapter dan placement; **tidak ada** eksekusi kernel fisik |
| Remote process worker | Backend `adapterproto` opsional (worker Go atau Rust); manfaat terukur hanya untuk matmul float32 besar, Pure Go sebagai fallback |

Operasi tensor lokal biasa di GoTorch **tidak memerlukan akses jaringan**. API terdistributed membutuhkan aplikasi menyediakan transport dan keanggotaan; lihat [known limitations](docs/public/guides/KNOWN_LIMITATIONS.md) sebelum mengandalkan fitur ini.

## Memulai (Quick start)

Pasang modul stabil:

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

| Alat | Keterangan |
|------|------------|
| [Go](https://go.dev/) | Diperlukan Go 1.27.4 (lihat `go.mod`); unduh di [go.dev/dl](https://go.dev/dl/) |
| GCC | **Tidak diperlukan** untuk build default atau suite tes biasa (diverifikasi dengan `CGO_ENABLED=0`). Hanya diperlukan untuk `go test -race` karena race runtime dibangun melalui CGo. Tanpa GCC, lewati race runs; semua yang lain tetap berfungsi. |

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

| Platform | Peran |
|----------|-------|
| Windows AMD64 | Utama (production primary) |
| Linux AMD64 | Kompatibilitas |
| Linux ARM64 | Kompatibilitas |

Lihat [platform support policy](docs/public/guides/PLATFORMS.md) untuk detail validasi.

## Dokumentasi

| Dokumen | Deskripsi |
|---------|-----------|
| [Documentation index](docs/public/README.md) | Indeks dokumentasi publik |
| [Progressive tutorials](docs/public/guides/PROGRESSIVE_TUTORIALS.md) | Tutorial bertahap |
| [Architecture](docs/public/guides/ARCHITECTURE.md) | Arsitektur sistem |
| [CPU compute](docs/public/guides/CPU_COMPUTE.md) | Komputasi CPU, SIMD, OpenBLAS |
| [Polyglot interoperability](docs/public/guides/POLYGLOT_INTEROPERABILITY.md) | Interoperabilitas multi-bahasa |
| [Memory model](docs/public/guides/MEMORY_MODEL.md) | Model memori |
| [API stability and versioning](docs/public/guides/API_STABILITY.md) | Kebijakan stabilitas API dan versi |
| [Known limitations](docs/public/guides/KNOWN_LIMITATIONS.md) | Keterbatalan yang diketahui |
| [Contributing](CONTRIBUTING.md) | Panduan kontribusi |
| [Changelog](CHANGELOG.md) | Catatan rilis |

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