# GoTorch

**Go-native deep-learning and numerical-computing framework.**

GoTorch is designed as a full deep-learning framework with a CPU-first hybrid compute engine and first-class distributed-computing architecture. It is an early pre-1.0 framework, not a production-ready deep-learning platform. Supported operations, compatibility and limitations are described in the [public documentation](docs/public/README.md).

> **Project status:** the framework is under active development. Exported APIs may change before the first stable release. Do not treat an interface, configuration entry or design note as evidence that a runtime capability is implemented; use the published compatibility matrices and executable examples.

## Go AI ecosystem guide

New contributors should start with the [Go AI ecosystem guide](docs/public/guides/AI_ECOSYSTEM.md). It maps real Go modules for training, model downloads and tokenizers, numerical computing, CPU feature detection, SIMD, BLAS and dataset formats.

GoTorch is its own framework. Projects such as [GoMLX](https://github.com/gomlx/gomlx) and [go-huggingface](https://github.com/gomlx/go-huggingface) provide useful Go-native capabilities, but their features are not automatically GoTorch features or dependencies.

## Module and package documentation

- **Go module:** `github.com/adhitiad/gotorch`
- **Documentation:** [pkg.go.dev/github.com/adhitiad/gotorch](https://pkg.go.dev/github.com/adhitiad/gotorch)
- **First preview target:** `v0.1.0-alpha.1`. The first public preview is intentionally versioned before `v1.0.0`. Exported APIs may change while the framework is developed; this release does not promise backward compatibility. See the [versioning and public API compatibility policy](docs/public/guides/API_STABILITY.md).

After the first preview tag is published, install the module with:

```bash
go get github.com/adhitiad/gotorch@v0.1.0-alpha.1
```

The root module provides a small compatibility facade. Reusable framework APIs are organized under `src/`:

```go
import (
	"github.com/adhitiad/gotorch/src/dtype"
	"github.com/adhitiad/gotorch/src/shape"
	"github.com/adhitiad/gotorch/src/tensor"
)
```

See the [publishing guide](docs/public/guides/PUBLISHING.md) for module tagging and pkg.go.dev indexing, the [release engineering guide](docs/public/guides/RELEASE_ENGINEERING.md) for native verification, changelog generation and artifact checksums, and the [support policy](docs/public/guides/SUPPORT_POLICY.md), [known limitations](docs/public/guides/KNOWN_LIMITATIONS.md) and [migration notes](docs/public/guides/MIGRATION.md) for upgrade decisions.

## Per-package usage guides

Step-by-step usage documentation covers every `src/` package, the root facade and every `cmd/` executable in four languages:

- [Bahasa Indonesia](docs/public/usage/id/README.md)
- [English](docs/public/usage/en/README.md)
- [日本語](docs/public/usage/jp/README.md)
- [中文](docs/public/usage/zh/README.md)

Runnable tutorials for inference, training and distributed use are in [progressive tutorials](docs/public/guides/PROGRESSIVE_TUTORIALS.md).

## Fundamental decisions

- **Scope:** tensors, automatic differentiation, neural networks, optimizers, data pipelines, training, inference, compiler, quantization, interoperability and distributed computing.
- **Compute:** CPU-first hybrid — Pure Go reference kernels, Go SIMD acceleration and optional BLAS/LAPACK adapters.
- **Distributed:** first-class in architecture, without imposing network overhead on local execution.
- **Platforms:** Windows AMD64 primary; Linux AMD64 and Linux ARM64 compatibility.
- **Accelerators:** optional GPU/TPU/NPU support is a 1.0.0 goal; none is a core dependency.

## Architecture

```text
Public API / Developer Tools
  |
Framework: Tensor · Autograd · NN · Optim · Data · Training
  |
Compiler: Graph IR · Shape Inference · Optimization · Fusion
  |
Unified Runtime: Scheduler · Executor · Memory Planner · Profiler
  |
+-----------------------+--------------------------+
| Local CPU Compute     | Distributed Compute      |
| Pure Go / SIMD / BLAS | Workers / Collectives    |
+-----------------------+--------------------------+
  |
Storage · RAM · Cache · NUMA · Network
```

## Repository layout

- `src/`: reusable Go framework packages and tests.
- `cmd/`: executable entry points (`package main`).
- `app/`: application composition, adapters and dependency wiring.
- `gotorch.go`: small public root-package facade.
- `docs/public/`: documentation intended for publication.
- Maintainer records are kept locally and are not part of the published tree.
- `AGENTS.md`: shared instructions for coding agents.
- `.agents/skills/`: portable reusable agent skills.
- `.agent/rules/`, `.agent/workflows/`, `.agent/templates/`: engineering rules and task playbooks.
- `community/`: governance, conduct, support, security and release policy.
- `.github/`: issue forms, PR template, CODEOWNERS, dependency updates and CI.

## Toolchain and commands

Use the Go version declared in `go.mod`.

```bash
go test ./...
go test -race ./...
go vet ./...
go test -bench=. -benchmem ./...
pwsh -NoProfile -File .github/scripts/validate-docs.ps1
```

The documentation checker validates links, usage-page coverage, public/private separation and marker-free public prose on Windows and CI.

## Governance and contribution

Read [CONTRIBUTING.md](CONTRIBUTING.md), [governance](community/GOVERNANCE.md), [code of conduct](community/CODE_OF_CONDUCT.md), [security policy](community/SECURITY.md) and [release process](community/RELEASE_PROCESS.md).

## License

GoTorch is licensed under the [MIT License](LICENSE).
