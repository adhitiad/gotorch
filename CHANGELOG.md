# Changelog

All notable changes will be documented here.

## [1.0.0] - 2026-12-01

### Accelerator support matrix (explicit)

The following accelerator combinations are declared for v1.0.0. All are opt-in, experimental, and hardware-free; the Pure Go CPU path remains the mandatory reference and never requires an accelerator.

| Accelerator | Build tag | Package | Platforms | Capability declarations | Kernel execution | Status |
|---|---|---|---|---|---|---|
| GPU reference backend | `gotorch_gpu` | `src/gpu` | Windows AMD64, Linux AMD64, Linux ARM64 (cross) | FP32, FP64 elementwise, reduce, matmul | Reference kernels on host byte buffers | Experimental |
| TPU adapter | `gotorch_tpu` | `src/tpu` | Windows AMD64, Linux AMD64, Linux ARM64 (cross) | FP16, BF16, Int8, MatrixMultiply, SparseMatMul, EmbeddingLookup, DynamicShapes | None (discovery, coverage, placement only) | Experimental |
| NPU adapter | `gotorch_npu` | `src/npu` | Windows AMD64, Linux AMD64, Linux ARM64 (cross) | FP16, Int8, Int4, TensorCore, MatrixMultiply, Convolution, QuantizedInt8, QuantizedInt4, NeuralNetwork, VisionAcceleration, AudioAcceleration | None (discovery, coverage, placement only) | Experimental |

**Supported combinations (hardware-free, opt-in, experimental):**
- Core CPU only (no build tags) — Pure Go reference, all platforms
- Core + GPU reference (`gotorch_gpu`) — Windows AMD64, Linux AMD64, Linux ARM64
- Core + TPU adapter (`gotorch_tpu`) — Windows AMD64, Linux AMD64, Linux ARM64
- Core + NPU adapter (`gotorch_npu`) — Windows AMD64, Linux AMD64, Linux ARM64
- Core + GPU + TPU + NPU (all tags together) — Windows AMD64, Linux AMD64, Linux ARM64

**Unsupported / not declared combinations:**
- Any physical GPU kernel execution (CUDA, DirectML, Metal, ROCm, Vulkan) — no vendor runtime is loaded or probed
- Any physical TPU/NPU kernel execution — adapters return static descriptors only
- Implicit device selection or environment-variable-based discovery — all devices must be explicitly configured
- Mixed precision on GPU without explicit `PrecisionPolicy` declaration — undeclared dtypes fail with `ErrUnsupportedDType`
- TPU mixed precision (Int4) and NPU BF16 — not declared in current prototypes
- Accelerator as mandatory dependency — core builds and tests without any accelerator tag
- CGO-dependent accelerator paths — `CGO_ENABLED=0` throughout

### Core framework

- Tensor engine, autograd, neural networks, optimizers, data pipelines, CPU compute (Pure Go reference, SIMD, OpenBLAS), scheduler, memory, compiler, training, inference, quantization, interoperability, distributed execution
- Accelerator backend contract — device/capability API, tensor placement, backend registration, coverage matrix, error taxonomy, hardware-free contract tests
- Optional GPU backend — opt-in discovery, bounded transfer, device tensor, mixed precision policy, reference kernel set (add, mul, relu, sum, matmul for FP32/FP64), differential parity evidence (max abs/rel error 0)
- TPU and NPU adapter prototypes — opt-in registration, static reference descriptors, declared coverage matrices, compiler placement integration, bounded operation tests
- 1.0.0 integration — platform support matrix, CI coverage (accel-contract job on Windows/Linux AMD64/Linux ARM64), parity and benchmark evidence, API stability notes (experimental, opt-in), full test matrix verification without accelerator SDK

### Verification evidence

- All tests pass on Windows AMD64 (primary), Linux AMD64 and Linux ARM64 (compatibility) with `CGO_ENABLED=0`
- Race tests pass on Linux runners (CI)
- Cross-build matrix: 15/15 combinations pass (3 platforms × 5 tag sets)
- Module graph: `github.com/adhitiad/gotorch`, `github.com/ebitengine/purego v0.11.3`, `golang.org/x/sys v0.50.0` only; 0 cgo packages; 0 accelerator SDK dependencies
- Supply-chain check passes with recorded allowlist
- Published examples (inference, training, distributed) run on all targets

### Known limitations

- No physical accelerator hardware is required or used; all GPU/TPU/NPU paths are reference prototypes
- GPU reference kernels execute scalar math on host byte buffers; benchmarks describe byte copies, not GPU throughput
- TPU/NPU coverage remains `experimental`; no entry is `parity-verified`
- v1.0.0 is the first stable major release; see [versioning and public API compatibility](docs/public/guides/API_STABILITY.md) for compatibility guarantees

## Unreleased

- Synchronized the published version to `0.1.2` across source, build, documentation and CLI examples after the `v0.1.2-rc` tag.

## [0.1.2] - 2026-11-30

- Added initial architecture and agent-governance documentation scaffold.
- Recorded full-framework, hybrid CPU, and first-class distributed decisions.
- Defined the engineering roadmap and platform support policy.
- Defined semantic versioning and public API compatibility rules.
- Added bounded Go fuzz targets for model parsers, tensor and message serialization, shapes, graph validation and distributed boundaries.
- Hardened untrusted model, graph and distributed message boundaries: checked wire lengths before allocation, copied decoded identifiers, rejected unknown message types and malformed graphs, bounded tensor arithmetic and corrected membership rank remapping.
- Corrected graph identity so every graph receives a non-zero stable identifier; plans and memory plans now inherit that identifier.
- Updated `github.com/ebitengine/purego` to v0.11.3.
- Added bounded stress and resource leak checks for memory pools, schedulers, in-memory transports and canceled collectives under the `stress` build tag.
- Added a reproducible benchmark collector, scheduled baseline artifacts for Windows AMD64, Linux AMD64 and Linux ARM64, and published baseline methodology and recorded results.
- Added shared native release verification for Windows AMD64, Linux AMD64 and Linux ARM64, including toolchain, formatting, test, vet, race, build and example checks.
- Added release automation that generates notes from `CHANGELOG.md`, builds command binaries for all supported targets and publishes SHA-256 checksums with a source manifest.
- Published known limitations, a version support policy and upgrade/migration notes with links from the public documentation index and release procedure.
- Completed the final architecture, dependency-license and supply-chain review: recorded the two-module allowlist with license hashes, added a repeatable supply-chain check, and documented the reviewed boundaries and residual limits.
