# GoTorch Canonical Planning Index — TASK_4 to TASK_13

> **Repository:** `github.com/adhitiad/gotorch`  
> **Authoritative branch:** `main`  
> **Project language:** Go  
> **Current published baseline:** v1.0.0  
> **Document type:** Internal maintainer planning. Do not copy planning statuses into `docs/public/`.

This file is the canonical index for the strategic workstreams TASK_4 through TASK_13. Detailed requirements and per-workstream progress live in the corresponding `TASK_*.md` files. Public documentation remains the source of truth for shipped API contracts, compatibility limits, platform support, and published performance evidence.

## 1. Workstream sequence

| ID | Workstream | Detailed plan | Related existing phase areas |
|---|---|---|---|
| TASK_4 | Advanced Tensor & Numerical Computing | [TASK_4.md](TASK_4.md) | Tensor, autograd, CPU compute, memory, quantization |
| TASK_5 | Advanced Compiler & Kernel Engineering | [TASK_5.md](TASK_5.md) | Compiler, execution planning, CPU/accelerator dispatch |
| TASK_6 | Transformer, LLM & Multimodal Engine | [TASK_6.md](TASK_6.md) | Neural networks, Transformers, tokenizer, interoperability |
| TASK_7 | Advanced Training & Distributed Learning | [TASK_7.md](TASK_7.md) | Training, optimizers, distributed execution and checkpoint |
| TASK_8 | Data Engine & Dataset Infrastructure | [TASK_8.md](TASK_8.md) | Dataset, sampler, DataLoader, tokenizer and multimodal data |
| TASK_9 | Production Inference & Deployment | [TASK_9.md](TASK_9.md) | Inference, generation, runtime, deployment and serving |
| TASK_10 | Developer Ecosystem & Model Hub | [TASK_10.md](TASK_10.md) | CLI, profiler, registry, extensions, docs and examples |
| TASK_11 | PyTorch Compatibility & Migration | [TASK_11.md](TASK_11.md) | ONNX, Safetensors, native formats, operator/model compatibility |
| TASK_12 | Competitive Benchmark & Performance Validation | [TASK_12.md](TASK_12.md) | CPU, compiler, training, inference, distributed benchmarks |
| TASK_13 | Production Hardening, Governance & Release | [TASK_13.md](TASK_13.md) | API stability, security, CI, platform support and releases |

## 2. Dependency order

1. TASK_4 stabilizes tensor ownership, numerical behavior, operation semantics, autograd, and memory.
2. TASK_5 consumes those contracts to optimize graphs, lower kernels, schedule execution, and plan memory.
3. TASK_6 builds complete model and multimodal workflows on TASK_4/TASK_5.
4. TASK_8 develops deterministic and scalable data pipelines for model and training workflows.
5. TASK_7 consumes model and data capabilities for advanced training and distributed learning.
6. TASK_9 packages supported model execution into offline and online inference/deployment paths.
7. TASK_10 improves discoverability, extension, local/remote model distribution, and developer tooling.
8. TASK_11 formalizes safe migration and semantic compatibility with PyTorch artifacts/workflows.
9. TASK_12 measures the capabilities using fair, reproducible baselines.
10. TASK_13 hardens and gates supported capabilities for future releases.

This order is a dependency guide, not a ban on parallel work. Parallel tasks may proceed only when their interface contracts and ownership boundaries are stable.

## 3. Relationship to published main-branch architecture

These workstreams must preserve the current GoTorch architecture:

- Go-native framework; no mandatory Python, C++, Rust, CUDA, DirectML, or vendor SDK dependency in core.
- Pure Go remains the correctness and portability reference.
- SIMD remains an opt-in experimental path for its declared operation/build coverage.
- OpenBLAS remains optional and limited to documented CBLAS operations unless new coverage is separately implemented and tested.
- Windows AMD64 is the primary platform; Linux AMD64 and Linux ARM64 are compatibility targets.
- GPU/TPU/NPU reference adapters are not physical hardware execution.
- Local tensor operations must remain network-free; distributed transport is opt-in at the application/runtime boundary.
- Public API and serialized formats follow `docs/public/guides/API_STABILITY.md`.
- Published documentation under `docs/public/` describes shipped behavior only; internal planning IDs/statuses stay under `docs/internal/planning/`.

## 4. Main-branch implementation baseline to preserve

The following are existing documented foundations, not permission to mark the broader workstream complete:

| Subsystem | Existing documented foundation | Explicit limitation to preserve |
|---|---|---|
| Tensor/storage | Owning tensor, metadata, views, copy, versioned snapshot | Tensor API alone does not imply broad arithmetic coverage |
| Autograd | Tape, VJP/JVP, gradient accumulation, selected differentiable ops | Not all NN/linalg/low-precision/higher-order operations are covered |
| CPU compute | Pure Go reference, opt-in SIMD, optional OpenBLAS adapter | SIMD is experimental and narrow; OpenBLAS currently SGEMM/DGEMM rank-2 matmul |
| Compiler | Typed graph, inference, validation, passes, placement, plans, cache | Limited op set, contiguous-layout assumption, no broad dynamic shape |
| NN/Transformer | Layers, attention primitives, normalization, RoPE, optimizer APIs | Primitive support is not a full pretrained model/generation guarantee |
| Data | Dataset, sampler, batching, transforms, bounded prefetch, JSONL/CSV streaming | Not a complete remote/multimodal dataset platform |
| Distributed | Identity, network collective APIs, manifests, integration tests | In-process reference/simulation and multi-host production are distinct support levels |
| Interoperability | Bounded Safetensors/native formats, restricted ONNX, HF metadata mapping | Metadata parsing is not full model construction; arbitrary pickle is not supported |
| Accelerator | Opt-in GPU host-memory reference path, TPU/NPU adapter contracts | No physical accelerator kernel execution |
| Production | SemVer, CI, release scripts, checksums, security/supply-chain documents | New features must add evidence and update limitations |

For exact behavior, use the linked published API/compatibility documents and their runnable tests. If this table conflicts with a newer published contract, update this index in the same reviewed change.

## 5. Crosswalk to existing architecture phases

The phase names below group existing subsystem responsibilities. A workstream may span more than one phase; the detailed task's acceptance criteria govern its scope.

| Phase area | Responsibility | Primary workstreams |
|---|---|---|
| Foundation/API policy | module, errors, CI, platform and public API rules | TASK_13 |
| Tensor engine | tensor storage, views, operations and numerical semantics | TASK_4 |
| Automatic differentiation | forward/reverse gradient correctness | TASK_4, TASK_7 |
| CPU compute | reference, SIMD, BLAS, backend dispatch | TASK_4, TASK_5, TASK_12 |
| Scheduler/memory | bounded parallelism, storage lifetime, memory planning | TASK_4, TASK_5, TASK_7 |
| Neural networks/transformers | layers, architectures, LLM and modality operators | TASK_6 |
| Data/tokenizer | sampling, loading, streaming and multimodal dataset | TASK_8 |
| Compiler | IR, passes, lowering, fusion and execution plans | TASK_5 |
| Training/inference runtime | optimization, checkpoint, generation and serving | TASK_7, TASK_9 |
| Quantization | low-precision semantics and quantized execution | TASK_4, TASK_6, TASK_7, TASK_9 |
| Distributed runtime | data/model parallelism, transport and recovery | TASK_7 |
| Model interoperability | import/export and migration | TASK_6, TASK_10, TASK_11 |
| Ecosystem/tooling | CLI, registry, extensions and developer workflow | TASK_10 |
| Production readiness | benchmark, security, governance and release | TASK_12, TASK_13 |
| Accelerator contract and adapters | placement, explicit fallback, experimental adapter and any later physical backend | TASK_5, TASK_9, TASK_12, TASK_13 |

## 6. Status policy

Use the status vocabulary inside each detailed task:

- **Planned:** requirement defined; implementation not complete.
- **In Progress:** implementation underway; acceptance criteria incomplete.
- **Blocked:** dependency, design, environment, or hardware prevents progress.
- **Implemented:** code and all applicable acceptance criteria complete.
- **Verified:** implementation evidence reviewed and required CI/integration/benchmark checks pass.

Do not mark a feature implemented because a package, interface, configuration option, document, mock, simulator, reference adapter, or capability bit exists.

## 7. Change control

- Work is based on `main`; do not copy stale branch-only planning assumptions without checking main source and published contracts.
- Public API/format/backend/architecture changes require the review and SemVer treatment defined in `API_STABILITY.md`.
- Update the relevant `TASK_*.md` and published contract only when code behavior changes.
- Public docs must not include internal task identifiers or planning status.
- Do not claim PyTorch API parity, production distributed learning, or physical GPU/TPU/NPU execution without evidence.
- Every performance claim must include the exact workload, hardware/software, dtype/precision, backend, thread policy, method, and raw result.
- Keep the task plan consistent with root `AGENTS.md`, current CI, and project architecture.
