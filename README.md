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

| Area                          | GoTorch stack                                                                                               |
| ----------------------------- | ----------------------------------------------------------------------------------------------------------- |
| **Language**                  | [Go 1.27](https://go.dev/dl/)                                                                               |
| **Core compute**              | Pure Go reference kernels (portable, required)                                                              |
| **Optional CPU acceleration** | Experimental SIMD; OpenBLAS adapter via build tag                                                           |
| **Framework**                 | Tensor, autograd, neural networks, optimizers, data, training, inference                                    |
| **Execution**                 | Graph compiler, runtime, scheduler, memory management, profiler                                             |
| **Interoperability**          | Quantization, model formats, extensions, externally produced Python artifacts, optional Rust compute worker |
| **Platforms**                 | Windows AMD64 (primary), Linux AMD64 and Linux ARM64 (compatibility)                                        |
| **Module**                    | [`github.com/adhitiad/gotorch`](https://pkg.go.dev/github.com/adhitiad/gotorch)                             |

## Compute and accelerator status

| Backend               | Status                                                                                                                          |
| --------------------- | ------------------------------------------------------------------------------------------------------------------------------- |
| Pure Go CPU           | Supported reference and portability path                                                                                        |
| SIMD                  | Experimental, opt-in, limited to documented operations                                                                          |
| OpenBLAS              | Optional build-tag adapter for a documented matrix-multiplication subset                                                        |
| GPU                   | Host-memory reference path; **does not** execute on a physical GPU                                                              |
| TPU / NPU             | Adapter and placement contracts; **no** physical kernel execution                                                               |
| Remote process worker | Optional `adapterproto` backend (Go or Rust worker); measured benefit only for large f32/f64 matmul, Pure Go fallback otherwise |

Ordinary local tensor operations in GoTorch **do not require network access**. Distributed APIs require applications to provide transport and membership; see [known limitations](docs/public/guides/KNOWN_LIMITATIONS.md) before relying on them.

## Current system status and known limitations

> **Last reviewed:** 9 December 2026. Repository baseline before this documentation update: `main` at `5b45e59`. [Go CI run #319](https://github.com/adhitiad/gotorch/actions/runs/48252365286) and [run #320](https://github.com/adhitiad/gotorch/actions/runs/48252706204) completed successfully; native Windows AMD64, Linux AMD64 and Linux ARM64 jobs passed. The API compatibility gate was skipped in both runs. Documentation validation run #206 exposed the missing T19.0 audit file addressed by this update.

### Verification status

- [x] **T25.0 — Dispatch:** regression tests pass on Linux AMD64 and Linux ARM64.
- [x] **T25.1 — Python fixture:** tokenizer is canonical LF, 226 bytes, and its SHA-256 matches the manifest and tokenizer metadata. `.gitattributes`, explicit LF export, and a CRLF regression test keep the artifact byte-identical across Windows and Linux.
- [x] **T25.2 — Windows formatting and release verification:** the bounded formatter replaces the previous all-files `gofmt` invocation that failed with `Argument list too long`. Native CI invokes the shared full release-verification script on Windows AMD64, Linux AMD64 and Linux ARM64. Go CI runs #319 and #320 passed their native test/release-verification matrices after the admission test was made deterministic.
- [ ] **T25.3 — Documentation, audit evidence and roadmap synchronization:** the missing registry audit record and consolidated polyglot evidence are being added; architecture support boundaries and stale roadmap references are being corrected. The overall task remains open until the full documentation validator and remaining roadmap synchronization pass.
- [x] **CI re-verification:** runs #319 and #320 are complete and successful. The API compatibility gate was skipped; all native platform, SIMD, accelerator-contract, and OpenBLAS jobs reported success.
- [ ] A successful CI run does not make every experimental backend or model format production-ready. See the limits below and the public compatibility matrix before deployment.

### Known capability limits

**Compute and hardware**

- [ ] **GPU:** the optional backend is a host-memory reference implementation. It does not execute kernels on a physical GPU; CUDA, ROCm, Metal and DirectML acceleration are not provided by the core.
- [ ] **TPU / NPU:** the adapters expose reference/placement contracts only. There is no physical TPU or NPU kernel execution.
- [ ] **SIMD:** experimental and opt-in (`GOEXPERIMENT=simd`). The documented path is limited to contiguous `float32`/`float64` add, subtract and multiply; other operations/layouts use the scalar reference path.
- [ ] **OpenBLAS:** optional and requires a configured native library. CBLAS acceleration is limited to rank-2 matrix multiplication; LAPACK coverage is limited to the documented dense solve, Cholesky and least-squares operations. It is not a general accelerator for every tensor operation.

**Models and framework interoperability**

- [ ] **ONNX:** only the declared IR/opset and executable operator subset is supported. Control-flow graphs, custom domains, dynamic-shape graphs, string tensors and unlisted quantization operators are rejected.
- [ ] **GGUF:** support is bounded to documented versions, tensor types and the declared `llama`, `mistral` and `qwen2` subset. K-quant/IQ tensor families are not decoded; generation uses full recomputation rather than an incremental KV-cache layout; batch execution is sequential; external-framework parity is not claimed.
- [ ] **Quantized checkpoints:** GPTQ, AWQ and EXL2 have limited dequantization components, but a complete quantized-checkpoint execution path is not claimed.
- [ ] **Hugging Face configs:** supported metadata parsing does not itself load weights, assemble a model or execute text generation.
- [ ] **PyTorch:** GoTorch is not a drop-in replacement for the Python `torch.*` API. There is no embedded Python or LibTorch runtime in the core, and `.pt`, `.ckpt` and `pytorch_model.bin` are not supported by the documented import path. Python is an optional external authoring/training/export toolchain, not a runtime dependency.
- [ ] **Rust:** the worker is an optional process adapter for a declared operation subset, not a Rust rewrite of the framework or a required dependency. Native worker and end-to-end `float64` conformance remain in the release-stabilization work.

**Runtime, distributed execution and memory**

- [ ] The bundled collective engines are deterministic single-process simulations. Multi-process ordering, retry, recovery and production multi-host behavior require deployment-level integration and verification.
- [ ] Distributed APIs do not create a production cluster by themselves. Applications must provide transport, worker membership, authentication and operational policies; test/no-op authenticators and in-memory transports are not production security.
- [ ] In-process extensions and workflow tools are not OS sandboxes. They run with the privileges of the calling process unless the application supplies external isolation.
- [ ] Mapped storage and materialization caches have explicit lifecycle/budget support, but eviction is not yet wired directly to KV-cache generation lifecycle. Some temporary autograd arithmetic and gradient-accumulation allocations are not included in the activation budget.
- [ ] ONNX executor output ownership and repeated `Run`/`Close` lifecycle need dedicated regression qualification (**T25.5**). Batched ONNX MatMul currently depends on the reference backend; SIMD/OpenBLAS paths are rank-2 only and the executor does not silently fall back (**T25.6**).

### Release-stabilization checklist (TASK_25)

- [x] **T25.0** — Dispatch test semantics and regression coverage.
- [x] **T25.1** — Python fixture, manifest, digest and runtime compatibility.
- [x] **T25.2** — Windows `gofmt` and native release verification.
- [ ] **T25.3** — Documentation links, audit evidence and roadmap synchronization.
- [ ] **T25.4** — SemVer, tag integrity and release pipeline.
- [ ] **T25.5** — ONNX executor ownership and repeated-run lifecycle.
- [ ] **T25.6** — Batched MatMul backend compatibility and fallback.
- [ ] **T25.7** — Native Rust worker verification and `float64` conformance.
- [ ] **T25.8** — Final cross-platform release-readiness review.

A checked box means the item has evidence at the stated scope; it does not imply that adjacent capabilities or the complete release gate have passed. See [Known limitations](docs/public/guides/KNOWN_LIMITATIONS.md), [API stability](docs/public/guides/API_STABILITY.md), [Go CI run #319](https://github.com/adhitiad/gotorch/actions/runs/48252365286), and [run #320](https://github.com/adhitiad/gotorch/actions/runs/48252706204).
---

## Quick start

Install the current module release (the v0.x pre-1.0 compatibility policy applies):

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

| Tool                  | Notes                                                                                                                                                                                                                                                                 |
| --------------------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| [Go](https://go.dev/) | Go 1.27 required (see `go.mod`); download at [go.dev/dl](https://go.dev/dl/)                                                                                                                                                                                          |
| GCC                   | **Not required** for the default build or normal test suite (verified with `CGO_ENABLED=0`). Only needed for `go test -race` because the race runtime is built through CGo (`CGO_ENABLED=1` plus a working `CC`). Without GCC, skip race runs; everything else works. |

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

| Platform      | Role          |
| ------------- | ------------- |
| Windows AMD64 | Primary       |
| Linux AMD64   | Compatibility |
| Linux ARM64   | Compatibility |

See the [platform support policy](docs/public/guides/PLATFORMS.md) for validation details.

## Documentation

| Document                                                                     | Description                         |
| ---------------------------------------------------------------------------- | ----------------------------------- |
| [Documentation index](docs/public/README.md)                                 | Public documentation index          |
| [Progressive tutorials](docs/public/guides/PROGRESSIVE_TUTORIALS.md)         | Progressive tutorials               |
| [Architecture](docs/public/guides/ARCHITECTURE.md)                           | System architecture                 |
| [CPU compute](docs/public/guides/CPU_COMPUTE.md)                             | CPU compute, SIMD, OpenBLAS         |
| [Polyglot interoperability](docs/public/guides/POLYGLOT_INTEROPERABILITY.md) | Multi-language interoperability     |
| [Memory model](docs/public/guides/MEMORY_MODEL.md)                           | Memory model                        |
| [API stability and versioning](docs/public/guides/API_STABILITY.md)          | API stability and versioning policy |
| [Known limitations](docs/public/guides/KNOWN_LIMITATIONS.md)                 | Known limitations                   |
| [Contributing](CONTRIBUTING.md)                                              | Contributing guide                  |
| [Changelog](CHANGELOG.md)                                                    | Release notes                       |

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
