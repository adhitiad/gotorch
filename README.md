# GoTorch v1.0.0 — First Stable Release

GoTorch reaches its first stable major release.

**GoTorch is a Go-native deep learning and numerical computing framework**, designed to bring a complete, modular AI computing ecosystem to the Go programming language.

Version 1.0.0 establishes the project's public API stability policy, core architecture, compute abstractions, testing standards, and cross-platform compatibility foundation.

## What's Included

### Core Deep Learning Framework

- Tensor operations and numerical computing.
- Automatic differentiation (Autograd).
- Neural networks and optimization algorithms.
- Data pipelines and model training.
- Model inference and quantization.
- Graph compiler and execution infrastructure.
- Memory management, scheduling, and profiling.
- Model interoperability and serialization.
- Distributed computing architecture.

### Hybrid CPU Computing

- Pure Go reference implementations.
- Experimental SIMD acceleration.
- Optional OpenBLAS integration.
- Explicit backend selection and execution contracts.

The Pure Go backend remains the correctness reference and requires no native accelerator dependencies.

### Experimental Accelerator Architecture

Version 1.0.0 introduces opt-in GPU, TPU, and NPU reference implementations.

- GPU: Experimental reference kernels operating on host memory buffers.
- TPU: Experimental adapter, capability discovery, and placement contracts.
- NPU: Experimental adapter, capability discovery, and placement contracts.

**Important:** These implementations do not provide physical GPU, TPU, or NPU kernel execution. Vendor runtimes and accelerator SDKs are not required.

### Platform Support

- Windows AMD64 — Primary platform.
- Linux AMD64 — Compatibility platform.
- Linux ARM64 — Compatibility platform.

The core framework supports hardware-independent execution with `CGO_ENABLED=0`.

### Engineering and Verification

- Cross-platform CI verification.
- Unit and integration tests.
- Race detection on Linux CI runners.
- Compiler and static analysis checks.
- Fuzzing and bounded stress testing.
- Benchmark methodology and performance baselines.
- Supply-chain and dependency verification.

The release verification matrix includes 15/15 successful platform and accelerator-tag build combinations.

## Support GoTorch

GoTorch is an open-source project. Contributions help support ongoing development, maintenance, documentation, and testing.

Scan the QR code below to support GoTorch via Saweria.

<p align="center">
  <img src="docs/assets/saweria-qr.png" alt="Saweria donation QR code for GoTorch" width="290" />
</p>

- [View the Saweria supporter leaderboard](https://saweria.co/widgets/leaderboard?streamKey=bccc29dd250a2a87b07f092a1eb90e4e)

Support GoTorch through Trakteer:

<p align="center">
  <a href="https://trakteer.id/dhitiaD" target="_blank" rel="noopener noreferrer">
    <img
      src="https://edge-cdn.trakteer.id/images/embed/trbtn-red-1.png?v=14-05-2025"
      height="40"
      alt="Trakteer Saya"
    />
  </a>
</p>

## Getting Started

Install GoTorch:

```bash
go get github.com/adhitiad/gotorch@v1.0.0
```

Import the framework:

```go
import (
    "github.com/adhitiad/gotorch/src/dtype"
    "github.com/adhitiad/gotorch/src/shape"
    "github.com/adhitiad/gotorch/src/tensor"
)
```

## Compatibility and Versioning

GoTorch v1.0.0 establishes Semantic Versioning for exported public APIs.

- Bug fixes and backward-compatible improvements follow the existing major version.
- Breaking public API changes require a new major version.
- Earlier release tags remain available for rollback and migration reference.

## Documentation

- [Project Documentation](https://github.com/adhitiad/gotorch/tree/main/docs/public)
- [Getting Started — Tutorials](https://github.com/adhitiad/gotorch/blob/main/docs/public/guides/PROGRESSIVE_TUTORIALS.md)
- [API Stability Policy](https://github.com/adhitiad/gotorch/blob/main/docs/public/guides/API_STABILITY.md)
- [Known Limitations](https://github.com/adhitiad/gotorch/blob/main/docs/public/guides/KNOWN_LIMITATIONS.md)
- [Contributing Guide](https://github.com/adhitiad/gotorch/blob/main/CONTRIBUTING.md)
- [Changelog](https://github.com/adhitiad/gotorch/blob/main/CHANGELOG.md)

---

**GoTorch v1.0.0 marks the beginning of a stable foundation for building deep learning, numerical computing, and distributed AI systems in Go.**

Built with Go. Designed for scalable AI computing.
