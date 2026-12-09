# GoTorch Architecture

## Product definition

GoTorch is a Go-native full deep-learning and computing framework. It provides tensor computation, automatic differentiation, neural networks, optimization, training, inference, graph compilation, quantization, model interoperability and distributed execution.

## Fundamental architecture decisions

1. Full framework scope; not inference-only.
2. Hybrid CPU compute: Pure Go reference, optional SIMD, optional BLAS/LAPACK.
3. Distributed computing is first-class in contracts and subsystem boundaries.
4. Windows AMD64 is primary production; Linux AMD64 and Linux ARM64 are compatibility targets.
5. GPU, TPU and NPU support remains optional and experimental (host-memory reference paths and adapter contracts, not physical device execution); vendor SDKs are not core dependencies.
6. Module path: `github.com/adhitiad/gotorch`.
7. Add a Go-native AI runtime and orchestration plane without narrowing the framework's training and numerical-computing scope.

## Repository package boundaries

- Reusable framework packages live under `src/<package>/`.
- Their import paths use `github.com/adhitiad/gotorch/src/<package>`.
- `cmd/<name>/main.go` owns executable entry points.
- `app/<name>/` owns application-level composition, dependency wiring and external adapters.
- Root `gotorch.go` is a small compatibility facade for the root module import, not a home for framework internals.

## Layers

### Public API and ecosystem
Developer API, CLI, examples, model registry, extensions and tooling.

### Framework
Tensor, autograd, neural-network modules, optimizers, loss, initialization, data, training and inference.

### Compiler and graph
Frontend graph, typed IR (including versioned serialized IR), shape inference, graph validation, optimization passes, fusion, semantic compile cache, memory planning, execution planning, and managed compiled sessions that plug into the runtime lifecycle. Executable operator/backend status is defined by the compatibility matrix in [COMPILER.md](COMPILER.md); a registered schema or pass alone is not proof of an executable kernel.

### Unified runtime
Scheduler, executor, kernel dispatcher, session lifecycle, memory management, profiling and cancellation.

### AI runtime and orchestration (planned)

Model artifact loading and execution, tokenizer/model binding, quantized CPU inference, bounded agent workflows, retrieval-augmented generation and a local-first distributed inference gateway. The planned operating capabilities extend this layer with a verifiable model registry, advanced inference scheduling, privacy-preserving observability, multi-tenant governance and worker-fleet lifecycle control. These are roadmap capabilities, not claims about the current release. The interoperability extension also defines language-neutral artifact and process-protocol boundaries for external Python research/training/export workflows and optional Rust compute workers; it does not make either language a core dependency. See the implementation checklist in [TASK.md](../../internal/planning/TASK.md), [ADR-0014](../adr/0014-go-native-ai-runtime-and-orchestration.md), [ADR-0015](../adr/0015-runtime-operations-governance-and-worker-lifecycle.md) and [ADR-0016](../adr/0016-polyglot-interoperability-and-optional-backend-adapters.md).

The first-party required runtime path is Go-native and must remain independent of Python, Rust, CGo and foreign-language inference processes. Python workflows are external artifact producers; optional Rust compute workers stay isolated behind versioned adapter policies. Pure Go remains the required reference/fallback path.

### Local compute
Pure Go kernels, architecture-specific SIMD and optional BLAS/LAPACK adapters.

### Distributed compute
Coordinator, workers, transport, collectives, placement, distributed tensors, checkpointing and recovery.

### Hardware and storage
System RAM, CPU cache, NUMA topology, network and optional accelerator extensions.

## Execution modes

- Eager execution for developer ergonomics and debugging.
- Compiled graph execution for optimized workloads.
- Local parallel execution for one host.
- Distributed execution for multi-process/multi-node workloads.

These modes should share tensor semantics and operator definitions while allowing different execution plans.

## Architectural boundaries

- Framework packages must not depend on concrete SIMD or BLAS implementations.
- Compiler must target runtime/kernel contracts rather than OS-specific details.
- Distributed transport must not leak into ordinary local tensor operations.
- Core module must compile without CGo or vendor SDKs.
- Optional optimized backends must have a reference fallback.

## Implementation checkpoint

The current implementation covers the documented contracts across tensor, storage, dtype, shape, Pure Go compute, opt-in SIMD, the optional OpenBLAS adapter, autograd, compiler, runtime, scheduler, memory, data, neural networks, optimizers, training, inference, interop, quantization, distributed identity and collectives, and platform detection. It remains CPU-first; GPU/TPU/NPU backends are optional and opt-in (see [known limitations](KNOWN_LIMITATIONS.md)), and core has no mandatory CGo/vendor SDKs. The Go-native AI Runtime & Orchestration layer is a planned extension: GGUF model execution, quantized ONNX graph execution, agent/RAG orchestration and a production distributed inference gateway are not claimed by this checkpoint. Capability status must be read from the published compatibility matrices and [known limitations](KNOWN_LIMITATIONS.md), not from package presence.

See the [architecture review](ARCHITECTURE_REVIEW.md), [dependency inventory](DEPENDENCIES.md) and [public documentation index](../README.md) for the reviewed boundaries and published contract set.
