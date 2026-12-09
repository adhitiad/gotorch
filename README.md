# GoTorch

<p align="center">
  <strong>A Go-native framework for deep learning and numerical computing.</strong><br/>
  CPU-first by design, with Pure Go as the portable correctness baseline.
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

GoTorch brings tensors, automatic differentiation, neural networks, training, inference, compilation, quantization, model interoperability, and distributed-computing contracts to Go — all without requiring Python, CGo, CUDA, DirectML, or a vendor accelerator SDK in the core.

> **Status:** v0.2.5. The core is CPU-first. Accelerator packages (GPU, TPU, NPU) are optional and experimental; their presence does **not** mean physical device execution is supported.

## At a glance

| Area | GoTorch stack |
|------|---------------|
| **Language** | [Go 1.27](https://go.dev/dl/) |
| **Core compute** | Pure Go reference kernels (portable, required) |
| **Optional CPU acceleration** | Experimental SIMD; OpenBLAS adapter via build tag |
| **Framework** | Tensor, autograd, neural networks, optimizers, data, training, inference |
| **Execution** | Graph compiler, runtime, scheduler, memory management, profiler |
| **Interoperability** | Quantization, model formats, extensions, externally produced Python artifacts, optional Rust compute worker |
| **Platforms** | Windows AMD64 (primary), Linux AMD64 and Linux ARM64 (compatibility) |
| **Module** | [`github.com/adhitiad/gotorch`](https://pkg.go.dev/github.com/adhitiad/gotorch) |

## Compute and accelerator status

| Backend | Status |
|---------|--------|
| Pure Go CPU | Supported reference and portability path |
| SIMD | Experimental, opt-in, limited to documented operations |
| OpenBLAS | Optional build-tag adapter for a documented matrix-multiplication subset |
| GPU | Host-memory reference path; **does not** execute on a physical GPU |
| TPU / NPU | Adapter and placement contracts; **no** physical kernel execution |
| Remote process worker | Optional `adapterproto` backend (Go or Rust worker); measured benefit only for large float32 matmul, Pure Go fallback otherwise |

Ordinary local tensor operations in GoTorch **do not require network access**. Distributed APIs require applications to provide transport and membership; see [known limitations](docs/public/guides/KNOWN_LIMITATIONS.md) before relying on them.

## Quick start

Install the stable module:

```bash
go get github.com/adhitiad/gotorch@v0.2.5
```

Run the inference example:

```bash
go run ./cmd/examples inference
```

See available examples:

```bash
go run ./cmd/examples help
```

## Toolchain

| Tool | Notes |
|------|-------|
| [Go](https://go.dev/) | Go 1.27 required (see `go.mod`); download at [go.dev/dl](https://go.dev/dl/) |
| GCC | **Not required** for the default build or normal test suite (verified with `CGO_ENABLED=0`). Only needed for `go test -race` because the race runtime is built through CGo (`CGO_ENABLED=1` plus a working `CC`). Without GCC, skip race runs; everything else works. |

**Windows (primary platform):** install [WinLibs MinGW-w64](https://winlibs.com/) (UCRT build):
```powershell
winget install BrechtSanders.WinLibs.POSIX.UCRT
```

**Linux:** `sudo apt install gcc` (Debian/Ubuntu) or `sudo dnf install gcc` (Fedora/RHEL).

Verify:
```powershell
gcc --version
go env CC CGO_ENABLED
$env:CC = 'gcc'
go test -race ./...
```

Gotcha observed on Windows: if `go env CC` shows `zig cc -target x86_64-windows-gnu`, race builds can fail at link time (`unable to find dynamic system library "synchronization"`). Override per shell with `$env:CC = 'gcc'`, or persist with `go env -w CC=gcc`. Without GCC, the full non-race suite still runs with `CGO_ENABLED=0 go test ./...`.

## Platform support

| Platform | Role |
|----------|------|
| Windows AMD64 | Primary |
| Linux AMD64 | Compatibility |
| Linux ARM64 | Compatibility |

See the [platform support policy](docs/public/guides/PLATFORMS.md) for validation details.

## Documentation

| Document | Description |
|----------|-------------|
| [Documentation index](docs/public/README.md) | Public documentation index |
| [Progressive tutorials](docs/public/guides/PROGRESSIVE_TUTORIALS.md) | Progressive tutorials |
| [Architecture](docs/public/guides/ARCHITECTURE.md) | System architecture |
| [CPU compute](docs/public/guides/CPU_COMPUTE.md) | CPU compute, SIMD, OpenBLAS |
| [Polyglot interoperability](docs/public/guides/POLYGLOT_INTEROPERABILITY.md) | Multi-language interoperability |
| [Memory model](docs/public/guides/MEMORY_MODEL.md) | Memory model |
| [API stability and versioning](docs/public/guides/API_STABILITY.md) | API stability and versioning policy |
| [Known limitations](docs/public/guides/KNOWN_LIMITATIONS.md) | Known limitations |
| [Contributing](CONTRIBUTING.md) | Contributing guide |
| [Changelog](CHANGELOG.md) | Release notes |

## Bahasa Indonesia / Indonesian

See [README.id.md](README.id.md) for the Indonesian-language version of this document.

## Support GoTorch

GoTorch is open source. Contributions help sustain development, maintenance, documentation, and testing.

<p align="center">
  <img src="docs/assets/qr.png" alt="Saweria donation QR code for GoTorch" width="240" />
</p>

- [View the Saweria supporter leaderboard](https://saweria.co/widgets/leaderboard?streamKey=bccc29dd250a2a87b07f092a1eb90e4e)

Support GoTorch through Trakteer:

<p align="center">
  <a href="https://trakteer.id/dhitiaD/tip" target="_blank">
    <img src="https://edge-cdn.trakteer.id/images/embed/trbtn-red-1.png?v=14-05-2025" height="40" alt="Support GoTorch on Trakteer" />
  </a>
</p>

## Versioning

GoTorch follows [Semantic Versioning](docs/public/guides/API_STABILITY.md) for supported exported APIs. Breaking changes require a new major version; see the [migration notes](docs/public/guides/MIGRATION.md) when upgrading.

<p align="center">
  <sub>Built with Go · Designed for portable AI computing</sub>
</p>