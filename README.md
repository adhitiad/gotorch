# GoTorch

<p align="center">
  <strong>A Go-native framework for deep learning and numerical computing.</strong>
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

GoTorch brings tensors, automatic differentiation, neural networks, training, inference, compilation, quantization, model interoperability, and distributed-computing contracts to Go.

> **Status:** v1.0.0. The core is CPU-first. Accelerator packages are optional and experimental; their presence does not mean physical GPU, TPU, or NPU execution is supported.

## At a glance

| Area                      | GoTorch stack                                                                   |
| ------------------------- | ------------------------------------------------------------------------------- |
| Language                  | [Go 1.27.4](https://go.dev/dl/)                                                 |
| Core compute              | Pure Go reference kernels                                                       |
| Optional CPU acceleration | Experimental SIMD; opt-in OpenBLAS adapter                                      |
| Framework                 | Tensors, autograd, neural networks, optimizers, data, training, and inference   |
| Execution                 | Graph compiler, runtime, scheduler, memory management, and profiler             |
| Interoperability          | Quantization, model formats, and extensions                                     |
| Platforms                 | Windows AMD64 (primary), Linux AMD64 and Linux ARM64 (compatibility)            |
| Module                    | [`github.com/adhitiad/gotorch`](https://pkg.go.dev/github.com/adhitiad/gotorch) |

The default core build does not require CGo, CUDA, DirectML, or a vendor accelerator SDK. Optional optimized backends retain a Pure Go correctness path.

## What you can build

- **Numerical workloads** — tensors, shapes, dtypes, storage, and CPU operations.
- **Differentiable models** — autograd, neural-network building blocks, and optimizers.
- **End-to-end workflows** — data loading, training, inference, and quantization.
- **Compiled execution** — graph validation and optimization, runtime planning, and scheduling.
- **Distributed applications** — explicit worker and collective contracts; see the limitations below.
- **Developer tooling** — command-line tools, examples, profiling, and model interoperability.

## Compute and accelerator status

| Backend     | Status                                                                   |
| ----------- | ------------------------------------------------------------------------ |
| Pure Go CPU | Supported reference and portability path                                 |
| SIMD        | Experimental, opt-in, and limited to documented operations               |
| OpenBLAS    | Optional build-tag adapter for a documented matrix-multiplication subset |
| GPU         | Optional host-memory reference path; does not execute on a physical GPU  |
| TPU / NPU   | Optional adapter and placement contracts; no physical kernel execution   |

GoTorch's ordinary local tensor operations do not require network access. Distributed APIs require applications to provide transport and membership; see [known limitations](docs/public/guides/KNOWN_LIMITATIONS.md) before relying on them.

## Quick start

Install the stable module:

```bash
go get github.com/adhitiad/gotorch@v1.0.0
```

Run the inference example:

```bash
go run ./cmd/examples inference
```

See the available examples:

```bash
go run ./cmd/examples help
```

## Toolchain

- [Go](https://go.dev/) — this repository requires Go 1.27.4 (see `go.mod`); downloads are available at [go.dev/dl](https://go.dev/dl/).
- GCC — **not required for the default build or the normal test suite** (the core is verified with `CGO_ENABLED=0`, and the optional OpenBLAS adapter loads its library dynamically without CGo). You only need a C compiler to run the race detector, `go test -race`, because the race runtime is built through CGo (`CGO_ENABLED=1` plus a working `CC`). Without GCC you simply skip race runs; everything else works.
  - **Windows (primary platform):** install [WinLibs MinGW-w64](https://winlibs.com/) (UCRT build; this repository's local race runs used WinLibs GCC 16.2.0 UCRT):
    ```powershell
    winget install BrechtSanders.WinLibs.POSIX.UCRT
    ```
    Alternatives: the direct installer from winlibs.com, or MSYS2 (`pacman -S mingw-w64-ucrt-x86_64-gcc`).
  - **Linux:** `sudo apt install gcc` (Debian/Ubuntu) or `sudo dnf install gcc` (Fedora/RHEL). macOS is not a supported target here, but `xcode-select --install` provides clang, which Go also accepts as `CC`.
  - **Verify and run:**
    ```powershell
    gcc --version
    go env CC CGO_ENABLED
    $env:CC = 'gcc'          # PowerShell; on Linux/macOS use: CC=gcc go test -race ./...
    go test -race ./...
    ```
    Gotcha observed on Windows: if `go env CC` shows `zig cc -target x86_64-windows-gnu`, race builds can fail at link time (`unable to find dynamic system library "synchronization"`). Override it per shell with `$env:CC = 'gcc'` as above, or persist it with `go env -w CC=gcc`. Without GCC, the full non-race suite still runs with `CGO_ENABLED=0 go test ./...`.

## Platform support

| Platform      | Role          |
| ------------- | ------------- |
| Windows AMD64 | Primary       |
| Linux AMD64   | Compatibility |
| Linux ARM64   | Compatibility |

See the [platform support policy](docs/public/guides/PLATFORMS.md) for validation details.

## Documentation

- [Documentation index](docs/public/README.md)
- [Progressive tutorials](docs/public/guides/PROGRESSIVE_TUTORIALS.md)
- [Architecture](docs/public/guides/ARCHITECTURE.md)
- [CPU compute](docs/public/guides/CPU_COMPUTE.md)
- [API stability and versioning](docs/public/guides/API_STABILITY.md)
- [Known limitations](docs/public/guides/KNOWN_LIMITATIONS.md)
- [Contributing](CONTRIBUTING.md)
- [Changelog](CHANGELOG.md)

## Support GoTorch

GoTorch is open source. Contributions help sustain development, maintenance, documentation, and testing.

<p align="center">
  <img src="docs/assets/saweria-qr.png" alt="Saweria donation QR code for GoTorch" width="240" />
</p>

- [View the Saweria supporter leaderboard](https://saweria.co/widgets/leaderboard?streamKey=bccc29dd250a2a87b07f092a1eb90e4e)

Support GoTorch through Trakteer:

<p align="center">
  <a href="https://trakteer.id/dhitiaD/tip" target="_blank">
    <img
      src="https://edge-cdn.trakteer.id/images/embed/trbtn-red-1.png?v=14-05-2025"
      height="40"
      alt="Support GoTorch on Trakteer"
    />
  </a>
</p>

## Versioning

GoTorch follows [Semantic Versioning](docs/public/guides/API_STABILITY.md) for supported exported APIs. Breaking changes require a new major version; see the [migration notes](docs/public/guides/MIGRATION.md) when upgrading.

<p align="center">
  <sub>Built with Go · Designed for portable AI computing</sub>
</p>
