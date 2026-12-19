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
  <a href="https://gotorch.adhitiad.my.id/">
    <img src="https://img.shields.io/badge/Website-gotorch.adhitiad.my.id-00C7B7?logo=netlify&logoColor=white" alt="GoTorch documentation website" />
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

**Want to run AI models from Go without a CGo, Python, or CUDA toolchain?** GoTorch is a CPU-first, Go-native deep-learning framework: tensors, automatic differentiation, neural networks, training, inference, compilation, quantization, model interoperability, and distributed-computing contracts in one Go module.

**The differentiator: zero-CGo CPU inference for a documented GGUF/ONNX subset.** The default build is verified with `CGO_ENABLED=0`; CGo is only needed for `go test -race` and the optional OpenBLAS path. A pinned Qwen2.5-0.5B-Instruct Q4_0 GGUF (supplied by you; not redistributed) loads, tokenizes, prefills, decodes and closes in Pure Go, with greedy-token parity against a pinned Ollama/llama.cpp reference on documented prompts and tolerances. The subset is deliberately bounded: read [known limitations](docs/public/guides/KNOWN_LIMITATIONS.md) and [performance baselines](docs/public/guides/PERFORMANCE_BASELINES.md) before treating GoTorch as a general-purpose runtime.

**Documentation website:** [gotorch.adhitiad.my.id](https://gotorch.adhitiad.my.id/) — browse the API reference, guides, multilingual usage pages, and architecture decisions online.

> **Status:** v0.2.7. The core is CPU-first. Accelerator packages (GPU, TPU, NPU) are optional and experimental; their presence does **not** mean physical device execution is supported.

## At a glance

| Area                          | GoTorch stack                                                                                               |
| ----------------------------- | ----------------------------------------------------------------------------------------------------------- |
| **Language**                  | [Go 1.27](https://go.dev/dl/)                                                                               |
| **Core compute**              | Pure Go reference kernels (portable, required)                                                              |
| **Optional CPU acceleration** | Experimental SIMD; OpenBLAS adapter via build tag                                                           |
| **Framework**                 | Tensor, autograd, neural networks, optimizers, data, training, inference                                    |
| **Execution**                 | Graph compiler, runtime, scheduler, memory management, profiler                                             |
| **Interoperability**          | Quantization, model formats, extensions, externally produced Python artifacts, optional Rust compute worker |
| **Platforms**                 | Windows AMD64 and Linux AMD64 (primary), Linux ARM64 (compatibility)                                        |
| **Module**                    | [`github.com/adhitiad/gotorch`](https://pkg.go.dev/github.com/adhitiad/gotorch)                             |
| **Website**                   | [gotorch.adhitiad.my.id](https://gotorch.adhitiad.my.id/) — online documentation portal                         |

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

> **Last reviewed:** 12 December 2026. Current module version is `v0.2.7`. [Go CI run 48741479604](https://github.com/adhitiad/gotorch/actions/runs/48741479604) and [Documentation validation 48741479750](https://github.com/adhitiad/gotorch/actions/runs/48741479750) passed on commit `c58eaf0` (native Windows/Linux AMD64/Linux ARM64 test matrix). The API compatibility gate was skipped on push (PR-only); end-to-end qualification, competitive-validation, and platform status for the TASK_32–TASK_36 capability subset is recorded in [TASK_37.md](docs/internal/planning/TASK_37.md) and its audit records.

### Verification status

Release stabilization is tracked in the canonical [TASK_25.md](docs/internal/planning/TASK_25.md). T25.0–T25.8 are verified through this release, following the audited candidate `v0.2.7-rc.1` and the final cross-platform readiness review; the GitHub About description has been updated and read back. This README intentionally does not duplicate the checklist.

### Known capability limits

**Compute and hardware**

- [ ] **GPU:** the optional backend is a host-memory reference implementation. It does not execute kernels on a physical GPU; CUDA, ROCm, Metal and DirectML acceleration are not provided by the core.
- [ ] **TPU / NPU:** the adapters expose reference/placement contracts only. There is no physical TPU or NPU kernel execution.
- [ ] **SIMD:** experimental and opt-in (`GOEXPERIMENT=simd`). The documented path is limited to contiguous `float32`/`float64` binary add/subtract/multiply/divide, unary neg/relu/exp/log, sum/mean reductions, and rank-2 matmul; other operations/layouts use the scalar reference path.
- [ ] **OpenBLAS:** optional and requires a configured native library. CBLAS acceleration is limited to rank-2 matrix multiplication; LAPACK coverage is limited to the documented dense solve, Cholesky and least-squares operations. It is not a general accelerator for every tensor operation.

**Models and framework interoperability**

- [ ] **ONNX:** only the declared IR/opset and executable operator subset is supported. Control-flow graphs, custom domains, dynamic-shape graphs, string tensors and unlisted quantization operators are rejected.
- [ ] **GGUF:** support is bounded to documented versions, tensor types and the declared `llama`, `mistral` and `qwen2` subset. Among K-quant types only Q6_K is decoded (Pure Go reference decoder plus opt-in direct packed execution, TASK_36); BF16 tensors decode to float32 on the reference path (TASK_39, storage decoding only — not a packed/compute target); other K-quant and IQ families are registered for block-size purposes only and are not decoded. Generation uses an incremental KV-state forward with an explicit full-recompute fallback for custom models, and there is no paged-attention kernel; batch execution is sequential by default; blanket external-framework parity is not claimed.
- [ ] **Quantized checkpoints:** GPTQ, AWQ and EXL2 have limited dequantization components, but a complete quantized-checkpoint execution path is not claimed.
- [ ] **Hugging Face configs:** metadata parsing, plan resolution and decoder-only Safetensors assembly are bounded to the declared `llama`/`mistral`/`qwen2` layout; one pinned SmolLM2 checkpoint is qualified locally (env-gated), including bounded SFT and LoRA tiers for that checkpoint, and no checkpoint, tokenizer or generation support is claimed beyond the documented subset. Parsing a config alone still does not prove executability.
- [ ] **Artifact contract:** the shared artifact/tensor manifests and adapter registry are available with seven built-in adapters — SafeTensors (single-file and indexed-shard), GGUF, native, and ONNX (TASK_38 thin adapters over the existing parsers), plus NPY, NPZ, and raw-manifest storage adapters (TASK_39) — all experimental; registration alone is not a support claim beyond each adapter's documented subset, and ONNX remains embedded-graph only in the adapter layer.
- [ ] **PyTorch and other checkpoint formats:** GoTorch is not a drop-in replacement for the Python `torch.*` API. There is no embedded Python or LibTorch runtime in the core, and `.pt`, `.pth`, `.bin` and `.ckpt` files are never loaded directly — a suffix never identifies a format. Trusted checkpoints migrate through the pinned, operator-invoked external converters in `tools/*-checkpoint-converter/` (PyTorch, TensorFlow, JAX/Flax-Orbax and MLX), which emit one SafeTensors artifact plus a strict conversion record that Go validates without the source framework; see the per-producer support matrix, exact commands and trust warnings in [MODEL_INTEROP.md](docs/public/guides/MODEL_INTEROP.md). Framework runtimes are optional external toolchains, not runtime dependencies, and model forward parity after conversion remains the TASK_43 gate.
- [ ] **Rust:** the worker is an optional process adapter for a declared operation subset, not a Rust rewrite of the framework or a required dependency. Native worker verification and end-to-end `float64` conformance are covered by TASK_25 T25.7 and its CI job; the Pure Go CPU baseline does not depend on the worker.

**Runtime, distributed execution and memory**

- [ ] The bundled local `CollectiveEngine` is a deterministic single-process simulation, while `NetworkCollectiveEngine` runs real collectives over a `Transport` (multi-process tested over TCP loopback). Multi-host ordering, retry/recovery at deployment level, and production multi-host behavior still require deployment-level integration and verification on independent physical hosts (TASK_31).
- [ ] Distributed APIs do not create a production cluster by themselves. Applications must provide transport, worker membership, authentication and operational policies; test/no-op authenticators and in-memory transports are not production security.
- [ ] In-process extensions and workflow tools are not OS sandboxes. They run with the privileges of the calling process unless the application supplies external isolation.
- [ ] Mapped storage and materialization caches have explicit lifecycle/budget support, but eviction is not yet wired directly to KV-cache generation lifecycle. Some temporary autograd arithmetic and gradient-accumulation allocations are not included in the activation budget.
- [ ] ONNX executor lifecycle/ownership is hardened and regression-qualified (**T25.5**: per-run value stores, retained caller-owned outputs, terminal idempotent `Close`). Batched ONNX MatMul falls back explicitly to the Pure Go reference backend, counted via `FallbackCount()`, when the caller's backend does not support the invocation (**T25.6**); SIMD/OpenBLAS paths remain rank-2 only and never fall back silently.

### Release-stabilization plan

See the canonical [TASK_25 release-stabilization checklist](docs/internal/planning/TASK_25.md). It records every release gate, evidence, and remaining limitation.

---

## Quick start

Requires Go 1.27. No GCC, Python or CUDA toolchain is needed for the default build.

Run the smallest end-to-end model example (an MLP; no model file, tokenizer or checkpoint needed):

```bash
go run ./cmd/inference
```

Run the inference-session example (bounded worker pool, submit, stats):

```bash
go run ./cmd/examples inference
```

Use GoTorch as a module (the v0.x pre-1.0 compatibility policy applies):

```bash
go get github.com/adhitiad/gotorch@v0.2.7
```

Inspect your machine, and inspect a GGUF's metadata if you already have one:

```bash
go run ./cmd/gotorch env
go run ./cmd/gotorch --format=json convert --gguf ./model.gguf
```

Real-model inference needs a supported checkpoint; the pinned qualification checkpoint is not redistributed. See all examples with `go run ./cmd/examples help`.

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
| Linux AMD64   | Primary       |
| Linux ARM64   | Compatibility |

See the [platform support policy](docs/public/guides/PLATFORMS.md) for validation details.

## Documentation

| Document                                                                     | Description                         |
| ---------------------------------------------------------------------------- | ----------------------------------- |
| [GoTorch Docs (website)](https://gotorch.adhitiad.my.id/)                      | Online documentation portal         |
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
- [Support the maintainer on BagiBagi](https://bagibagi.co/adhitiad)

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

---

## Contributors

Contributors with their GitHub profile photos, read from the [`/repos/adhitiad/gotorch/contributors`](https://api.github.com/repos/adhitiad/gotorch/contributors) endpoint:

| | Kontributor | Commit |
|---|---|---:|
| <img src="https://avatars.githubusercontent.com/u/68454354?v=4" width="40" alt="adhitiad"> | [adhitiad](https://github.com/adhitiad) | 693 |
| <img src="https://avatars.githubusercontent.com/in/29110?v=4" width="40" alt="dependabot[bot]"> | [dependabot[bot]](https://github.com/dependabot[bot]) | 5 |