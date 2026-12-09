# GoTorch Engineering Task Plan — P0 to P28

> **This is the canonical phase checklist for humans and coding agents.**
> Root instructions: [`AGENTS.md`](../../../AGENTS.md) · Public architecture: [`ARCHITECTURE.md`](../../public/guides/ARCHITECTURE.md) · Core contracts: [`CORE_CONTRACTS.md`](../../public/guides/CORE_CONTRACTS.md)

- **Repository:** `github.com/adhitiad/gotorch`
- **Authoritative branch:** `main`
- **Current published version:** `v1.0.0`
- **Planning model:** P0–P28 are the canonical implementation phases. TASK_4–TASK_24 are detailed strategic workstreams mapped to those phases.
- **Current main baseline:** P0–P13 core framework foundations are present in the shipped v1.0.0 tree, with the exact support boundaries documented under `docs/public/`. P14 accelerator contracts and hardware-free parity policies are present. The opt-in GPU implementation is a host-memory reference path; TPU/NPU packages are adapter/placement contracts and do not run physical kernels. Consequently, physical GPU/TPU/NPU execution and promotion to hardware-supported status remain open work. The Go-native AI Runtime & Orchestration and follow-on operations roadmap is planned across P18–P28 / TASK_14–TASK_24; this planning-only update does not add GGUF or quantized ONNX execution, agent/RAG orchestration, a production inference gateway, model registry lifecycle, advanced serving scheduling, operational telemetry, multi-tenant governance, worker fleet orchestration or cross-language adapter/worker implementations.
- **Current status:** P12-001/P12-002/P12-003/P12-004/P12-005/P12-006/P12-007/P12-008 are implemented and none remain open. P13-001/P13-002/P13-003/P13-004/P13-005/P13-006/P13-007/P13-008/P13-009/P13-010 are implemented and none remain open. P14-001/P14-002/P14-003/P14-004/P14-005/P14-006/P14-007 are implemented and none remain open. P15-001/P15-002/P15-003/P15-004/P15-005/P15-006 remain open. P16-001/P16-002/P16-003/P16-004/P16-005/P16-006 remain open. P17-002/P17-004/P17-005 are implemented and P17-001/P17-003/P17-006 remain open.
- **Important:** a release tag, package, interface, mock, reference adapter, capability bit, or passing hardware-free test does not prove production hardware execution. P-phase checkboxes must be backed by source/test evidence and public support documentation.

---

## 1. Project definition

GoTorch is a Go-native, full deep-learning and numerical-computing framework. It is not limited to model inference. The intended system covers tensor storage and operations, automatic differentiation, neural-network modules, optimizers, data pipelines, CPU execution, graph compilation, training, inference, quantization, model interoperability, and distributed execution.

### Design constraints

- **CPU-first, hybrid implementation:** Pure Go provides the portable correctness reference. SIMD and optional BLAS/LAPACK are optimized implementations, never mandatory dependencies.
- **Distributed by design:** distributed identity, placement, membership, serialization boundaries, cancellation, and failure semantics are considered early. Local execution must not pay network overhead.
- **Platform commitments:** Windows AMD64 is the primary production target. Linux AMD64 and Linux ARM64 are compatibility targets.
- **Accelerators:** GPU, TPU and NPU backends are optional 1.0.0 work tracked in P14–P17. Core must still build without CUDA, DirectML, CGo, or vendor SDKs, and the Pure Go CPU path remains the mandatory reference.
- **Numerical correctness:** optimizations must be compared against the reference path using documented tolerances. Performance claims require reproducible benchmarks.
- **Security:** model files, checkpoints, datasets, graph definitions, and messages received from remote workers are untrusted input.

### Why GoTorch is organized in phases

Deep-learning frameworks have tightly coupled subsystems. Tensor layout affects kernels; kernels affect scheduling; scheduling affects memory lifetime; autograd depends on tensor semantics; training depends on autograd and data input; distributed training depends on all of those. The P0–P28 sequence makes those dependencies explicit so agents do not build isolated modules that later conflict.

### Task workflow branch routing

All task work for this canonical plan targets `main`, in accordance with the current root `AGENTS.md`. Do not push or commit to `main`, accelerator branches, or other feature branches unless the repository owner changes the root policy in a reviewed update. Never force-push or rewrite history.

## 2. Repository layout and source-code placement

All reusable Go framework packages belong under `src/`. This is the project's explicit directory convention. Go module import paths therefore include `/src/`.

```text
gotorch/
├── AGENTS.md                    # universal project instructions for coding agents
├── go.mod                       # module root; never move into src/
├── gotorch.go                   # public root-package facade / compatibility entry point
├── gotorch_test.go              # tests for the root facade
├── src/                         # reusable Go framework packages
│   ├── dtype/
│   ├── errs/
│   ├── shape/
│   ├── tensor/
│   ├── storage/
│   ├── compute/
│   ├── runtime/
│   ├── platform/
│   ├── distributed/
│   ├── autograd/                # introduced when P2 begins
│   ├── nn/                      # introduced when P5 begins
│   ├── optim/                   # introduced when P5 begins
│   ├── data/                    # introduced when P6 begins
│   ├── compiler/                # introduced when P7 begins
│   ├── training/                # introduced when P8 begins
│   ├── inference/               # introduced when P8 begins
│   ├── quantization/            # introduced when P9 begins
│   └── interop/                 # introduced when P11 begins
├── cmd/                         # executable entry points; package main lives here
│   └── <tool-or-server>/main.go
├── app/                         # app composition, adapters, dependency wiring
├── docs/                        # architecture, ADRs, TASK.md, specifications
├── .agents/skills/              # portable agent skill definitions (SKILL.md)
├── .agent/rules/                # domain-specific engineering rules
├── .agent/workflows/            # repeatable repository workflows
├── .agent/templates/            # implementation and review templates
├── .github/                     # CI, issue forms, PR templates, CODEOWNERS
└── community/                   # governance and contributor policies
```

The folders shown for future phases are **planned locations**, not a requirement to create empty directories now.

### Placement rules

| Code or asset                                                  | Location                                                                  | Rule                                                                                                                   |
| -------------------------------------------------------------- | ------------------------------------------------------------------------- | ---------------------------------------------------------------------------------------------------------------------- |
| Reusable Go libraries and framework packages                   | `src/<package>/`                                                          | All framework implementation packages go here                                                                          |
| Go package tests                                               | Beside the package in `src/<package>/*_test.go`                           | Keep unit tests close to implementation                                                                                |
| Executable CLI/server/worker                                   | `cmd/<name>/main.go`                                                      | `package main` is allowed here                                                                                         |
| Application composition root, app-specific adapters and wiring | `app/<name>/`                                                             | Keep app-specific code out of reusable framework packages                                                              |
| Root public package facade                                     | `gotorch.go`                                                              | The current root facade stays to preserve `github.com/adhitiad/gotorch` imports; do not place framework internals here |
| Root facade tests                                              | `gotorch_test.go`                                                         | Test only the root public facade                                                                                       |
| Go fixtures used only by tests                                 | `src/<package>/testdata/`                                                 | Use Go's standard testdata convention                                                                                  |
| Go code generation templates/tools                             | `src/` for reusable generator libraries; `cmd/` for executable generators | Generated output must have a clear owner and regeneration command                                                      |
| Docs, YAML, TOML, JSON, Makefile, workflows                    | Their existing root/docs/config directories                               | These are not Go source and do not belong in `src/`                                                                    |
| Web/UI assets and frontend apps, if ever added                 | `app/` or a dedicated frontend workspace                                  | Do not mix frontend code into core Go packages                                                                         |

**Import rule:** packages in `src/` import each other using paths such as `github.com/adhitiad/gotorch/src/dtype`, `github.com/adhitiad/gotorch/src/tensor`, and `github.com/adhitiad/gotorch/src/storage`.

**Do not:**

- Add new reusable framework packages at the repository root.
- Put `package main` in core library packages.
- Put CLI flags, HTTP handlers, or service wiring inside tensor/autograd/kernel packages.
- Create empty folders just to reserve a future phase.
- Move `go.mod`, `AGENTS.md`, docs, CI, governance, or repository metadata into `src/`.
- Change the root module path to include `/src`. Only package import paths include `/src`.

---

## 3. Phase map and dependency order

| Phase | Name                                                  | Main result                                                                                                             | Depends on                         |
| ----- | ----------------------------------------------------- | ----------------------------------------------------------------------------------------------------------------------- | ---------------------------------- |
| P0    | Foundation                                            | Stable module conventions, contracts, error model, CI and repository rules                                              | —                                  |
| P1    | Tensor Engine                                         | Owned tensor values, storage, views, shape and indexing operations                                                      | P0                                 |
| P2    | Automatic Differentiation                             | Forward/reverse AD and gradient lifecycle                                                                               | P1                                 |
| P3    | CPU Compute                                           | Pure Go reference kernels, safe dispatch, SIMD and optional BLAS                                                        | P1                                 |
| P4    | Scheduler & Memory                                    | Bounded parallel execution and explicit memory reuse/lifetime                                                           | P1, P3                             |
| P5    | Neural Networks, Transformers & PEFT                  | Modules, transformer architectures, optimizers and native adapters                                                      | P2, P3, P4                         |
| P6    | Data & Tokenizer Engine                               | Dataset, tokenizers, samplers, batching, DataLoader and transforms                                                      | P0, P4                             |
| P7    | Compiler & Graph Optimization                         | Typed graph IR, validation, optimization and execution plans                                                            | P1, P3, P4                         |
| P8    | Training & Inference Runtime                          | Generation, SFT, DPO/RL trainers, evaluation, checkpoint and resume                                                     | P5, P6, P7                         |
| P9    | Quantization & QLoRA                                  | Mixed precision, INT8/INT4, NF4/FP4 and quantized execution                                                             | P3, P5, P8                         |
| P10   | Distributed & Accelerated Runtime                     | Launcher, data parallelism, sharding, collectives and recovery                                                          | P8; identity contracts start in P0 |
| P11   | Model Interoperability                                | Hugging Face configs/weights, ONNX, Safetensors and native model format                                                 | P1, P5, P8                         |
| P12   | Ecosystem & Tooling                                   | CLI, profiler, registry, extension APIs, examples and tutorials                                                         | P8–P11                             |
| P13   | Production Readiness                                  | Security, stability, performance, release engineering and supportability                                                | P0–P12                             |
| P14   | Accelerator Backend Contract                          | Optional device/capability contract, placement, fallback and parity policy                                              | P0–P13                             |
| P15   | Optional GPU Backend                                  | Opt-in GPU discovery, transfer, kernels and runtime dispatch                                                            | P14, P3, P4, P7, P8                |
| P16   | Optional TPU/NPU Adapters                             | Vendor-neutral adapter extensions for TPU and NPU runtimes                                                              | P14, P3, P7                        |
| P17   | 1.0.0 Accelerator Integration                         | Public matrix, hardware-free CI, parity evidence and release notes                                                      | P13–P16                            |
| P18   | Go-Native Model Runtime & Quantized Loading           | Bounded GGUF/ONNX readers, model assembly and executable quantized CPU subset                                           | P5, P6, P8, P9, P11, P13           |
| P19   | Off-Heap Memory & Model Residency                     | Correct mapped storage lifecycle, bounded mapped regions, model residency and memory budgets                            | P1, P4, P8, P18                    |
| P20   | Agent Workflow & RAG Engine                           | Typed workflows, scoped tools, durable state, ingestion, embeddings and retrieval                                       | P6, P8, P18, P19                   |
| P21   | Distributed Inference Gateway                         | Local-first serving API, worker directory, routing, streaming and multi-node controls                                   | P10, P18, P19, P20                 |
| P22   | AI Runtime Integration & Qualification                | End-to-end model, memory, RAG and gateway verification with production evidence                                         | P18–P21, P12, P13                  |
| P23   | Model Registry & Artifact Supply Chain                | Immutable model revisions, manifests, integrity, provenance, compatibility resolution and retention                     | P18, P22, P12, P13                 |
| P24   | Advanced Inference Scheduling & Optimization          | Fair admission, continuous batching, chunked prefill, KV-cache blocks and bounded adaptive scheduling                   | P18, P19, P21, P22                 |
| P25   | Runtime Observability & Operational Reliability       | Bounded metrics, traces, redacted logs, diagnostics, profiling and SLO evidence                                         | P12, P13, P18–P22                  |
| P26   | Multi-Tenant Governance & Resource Accounting         | Trusted identity, policy enforcement, quotas, usage metering, isolation and audit                                       | P13, P20, P21, P23, P25            |
| P27   | Worker Fleet Lifecycle & Deployment Orchestration     | Secure enrollment, desired-state reconciliation, rollout, drain, rollback and recovery                                  | P10, P13, P21, P23, P25, P26       |
| P28   | Polyglot Interoperability & Optional Backend Adapters | Versioned language-neutral artifacts and protocols; optional Python tooling and Rust compute adapters; Pure Go fallback | P11, P18, P19, P21, P23, P24, P27  |

**Dependency rule:** Do not implement a phase by bypassing an unfinished dependency. A narrow prototype may be proposed as an experiment, but it must be labelled experimental and must not silently become a public contract.

### 3.1 Go-Native AI Stack — architecture and acceptance contract

GoTorch targets first-party Go implementations of workflows commonly associated with Transformers, PEFT, bitsandbytes, TRL and Accelerate. This is **functional capability coverage**, not a promise to clone Python APIs or provide drop-in compatibility with those projects.

**Hard language constraint:** GoTorch-owned model architecture, tokenizers, file parsers, kernels, optimizers, trainers and runtime orchestration must be implemented in Go. The supported CPU path must not require Python, Python subprocesses, CGo, Rust, C or C++ components. Pure Go scalar kernels are the reference path; optional SIMD implementations must have a tested scalar fallback. Do not add Python bindings or shell-outs as a hidden implementation shortcut. P28 allows only external Python authoring/training/export workflows and optional isolated Rust compute adapters; neither changes the Go-only core requirement or the Pure Go reference path.

| Capability               | Native Go deliverables                                                                                                                                                                                                                                   | Phase ownership |
| ------------------------ | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | --------------- |
| Transformers             | Config/model registry; embeddings; positional encoding and RoPE; LayerNorm/RMSNorm; MHA/GQA/MQA; attention masks; FFN/SwiGLU; encoder/decoder blocks; tokenizer support; KV cache; generation/sampling; supported Hugging Face config and weight loading | P5, P6, P8, P11 |
| PEFT                     | Freeze/select parameters; adapter injection; LoRA first; adapter checkpointing and merge/unmerge; later IA3 and prompt/prefix tuning; QLoRA integration                                                                                                  | P5, P8, P9, P11 |
| bitsandbytes-equivalent  | Blockwise INT8; NF4/FP4 4-bit weight quantization; quantization scales and double quantization; quantized matmul; 8-bit optimizer states; numerical error/accuracy controls                                                                              | P3, P5, P9      |
| TRL-style training       | Instruction/preference datasets; SFT; reward-model training; DPO; PPO/RLHF as an advanced follow-on; evaluation and deterministic recipes                                                                                                                | P6, P8          |
| Accelerate-style runtime | Runtime/device abstraction; gradient accumulation/checkpointing; mixed precision; worker launcher/topology; CPU-first data parallelism; sharded state and distributed checkpoint/recovery                                                                | P4, P8, P9, P10 |

**Supported scope must be explicit.** Each model claim lists architecture/config, tokenizer, weight format, dtype, inference path and tested platform. Each training claim lists objective, optimizer, data schema, checkpoint state and numerical acceptance criteria. No blanket “full compatibility” claim is allowed from one passing example.

**Delivery order:** transformer blocks and a small reference model → tokenizer/data pipeline and model loading → inference/generation → LoRA → SFT and DPO → reward modeling and PPO → INT8/NF4/FP4 and QLoRA → multi-process and sharded execution. GPU/vendor acceleration is not a prerequisite for the portable Go CPU path. Optional accelerator work is staged in P14–P17 for 1.0.0 and must preserve this CPU-first order.

**Go-native stack exit gate:** on a clean supported machine, Go tooling alone can build and test GoTorch, load a declared model, tokenize input, run inference and execute each declared Go-native training recipe. CI verifies the required path does not invoke a Python interpreter or foreign-language runtime.

---

## 4. Detailed phase checklists

Checkboxes are the implementation record. Only mark an item complete when its code/documentation exists and its relevant tests pass. A passing test on an earlier commit does not automatically validate a later refactor.

### P0 — Foundation

**Purpose:** create a stable engineering base so independent contributors and agents can implement later phases without inventing incompatible tensor, memory, compute, runtime, or distributed contracts.

**Deliverables:** module/package conventions, public error taxonomy, dtype and shape definitions, tensor metadata, storage ownership contract, compute backend contract, runtime lifecycle, platform matrix, distributed identity, tests, CI, architecture documents, contributor and agent instructions.

**Current status:** maintainer review is complete, edge-case fixes are covered by regression tests, and the reviewed implementation passed the native three-platform CI matrix. See P0 API Review (maintainer evidence to be linked after main-branch review) for scope, findings, accepted constraints, and compatibility notes.

- [x] `P00-001` Define module path, supported Go toolchain, architecture constraints and package naming.
- [x] `P00-002` Define stable sentinel errors and wrapping conventions.
- [x] `P00-003` Implement dtype identifiers, validity checks, byte widths and numeric classification.
- [x] `P00-004` Implement immutable shape metadata, scalar/empty semantics and checked element-count arithmetic.
- [x] `P00-005` Implement tensor dtype/shape/stride/layout metadata and checked byte-span calculation.
- [x] `P00-006` Define storage handle, retain/release, allocator and overflow-safe range contracts.
- [x] `P00-007` Define kernel specification, invocation, backend interface and pre-dispatch validation.
- [x] `P00-008` Implement runtime component lifecycle, rollback and reverse shutdown.
- [x] `P00-009` Define distributed run/worker identity and membership validation.
- [x] `P00-010` Define primary and compatibility platform classification.
- [x] `P00-011` Add boundary tests for dtype, shape, metadata, storage range, lifecycle and distributed membership.
- [x] `P00-012` Document architecture, contracts, platform and security boundaries.
- [x] `P00-013` Establish cross-platform CI for Windows AMD64, Linux AMD64 and Linux ARM64.
- [x] `P00-014` Move reusable Go packages into `src/`, update internal imports, and move portable skills into `.agents/skills/`.
- [x] `P00-015` Verify the post-migration and maintainer-review fixes with native Windows AMD64, Linux AMD64 and Linux ARM64 CI ([GitHub Actions run](https://github.com/adhitiad/gotorch/actions/runs/45931933483) passed on reviewed implementation commit `7fa620879b36b16d618c994d1d5f94d925c95532`).
- [x] `P00-016` Complete maintainer review of exported contracts, edge cases and API stability (review record (maintainer evidence to be linked after main-branch review)).
- [x] `P00-017` Close P0 after all exit gates were verified, the phase checklist reviewed, and the maintainer decision recorded in the P0 review/implementation documents.

**P0 is not a tensor engine.** No tensor arithmetic, concrete production allocator, CPU kernel library, SIMD implementation, BLAS binding, graph executor, trainer or distributed transport is claimed complete by P0.

**P0 exit gates:** core packages compile; tests and vet pass; native CI passes on the declared platform matrix; no mandatory CGo/vendor SDK; public contracts are reviewed; documentation matches actual behavior.

### P1 — Tensor Engine

**Purpose:** turn metadata and storage contracts into usable tensor values with explicit ownership, indexing, view, stride and data-layout semantics.

**Deliverables:** concrete CPU storage/allocator, owning Tensor API, constructors, indexing, views, strides, slicing, reshape/transpose, broadcasting metadata, copy/contiguous operations and safe serialization primitives.

- [x] `P01-001` Design `Tensor` ownership, close/release semantics and zero value behavior (review (maintainer evidence to be linked after main-branch review)).
- [x] `P01-002` Implement a Pure Go heap-backed storage allocator and independently retained handles (review and CI (maintainer evidence to be linked after main-branch review)).
- [x] `P01-003` Implement tensor constructors and typed data access without unsafe aliasing (review and CI (maintainer evidence to be linked after main-branch review)).
- [x] `P01-004` Implement row-major indexing and checked multidimensional offset calculation ([metadata API](../../public/api/TENSOR_API.md#typed-access-and-indexing)) (review (maintainer evidence to be linked after main-branch review)).
- [x] `P01-005` Implement views and define aliasing/overlapping-write rules ([view semantics](../../public/api/TENSOR_API.md#views-and-aliasing)) (review (maintainer evidence to be linked after main-branch review)).
- [x] `P01-006` Implement slice, narrow/select, reshape and transpose metadata operations ([view API](../../public/api/TENSOR_API.md#views-and-aliasing)) (review (maintainer evidence to be linked after main-branch review)).
- [x] `P01-007` Implement broadcast shape inference and validation ([broadcast API](../../public/api/TENSOR_API.md#views-and-aliasing)) (review (maintainer evidence to be linked after main-branch review)).
- [x] `P01-008` Implement contiguous conversion and explicit copy semantics ([copy API](../../public/api/TENSOR_API.md#copy-and-contiguous-conversion)) (review (maintainer evidence to be linked after main-branch review)).
- [x] `P01-009` Add property tests for indexing, stride, view aliasing and round-trip reshape ([property tests](../../../src/tensor/metadata_ops_test.go)) (review (maintainer evidence to be linked after main-branch review)).
- [x] `P01-010` Add benchmarks for allocation, view creation, indexing and copy ([benchmarks](../../../src/tensor/tensor_bench_test.go)) (review (maintainer evidence to be linked after main-branch review)).
- [x] `P01-011` Document public Tensor API and ownership examples ([Tensor API](../../public/api/TENSOR_API.md), ownership review (maintainer evidence to be linked after main-branch review)) (review (maintainer evidence to be linked after main-branch review)).

**P1 exit gates:** overflow and bounds checks are covered; views retain storage; aliasing behavior is deterministic and documented; scalar, empty, contiguous and non-contiguous cases pass; Linux race tests pass; the native Windows AMD64/Linux AMD64/Linux ARM64 CI matrix passes. The latest follow-up verification for the empty-view fix is [Go CI 45939341927](https://github.com/adhitiad/gotorch/actions/runs/45939341927) and [Documentation validation 45939341916](https://github.com/adhitiad/gotorch/actions/runs/45939341916); the focused fix run is [Go CI 45939252569](https://github.com/adhitiad/gotorch/actions/runs/45939252569). The benchmark smoke job is now part of the canonical Go CI workflow.

**Accepted limits:** negative strides are not supported; `Reshape` is a view and requires contiguous input; bulk writes to overlapping broadcast layouts return `errs.ErrOverlappingWrite`; custom-storage strided writes are not transactional; empty views may retain a base offset past the last reachable source element because they never dereference storage; the versioned binary snapshot is pre-1.0 and is not a permanent checkpoint compatibility promise. Tensor arithmetic and CPU kernels are later-phase work.

### P2 — Automatic Differentiation

**Purpose:** provide mathematically correct differentiation that can power neural-network training and custom differentiable operations.

**Deliverables:** graph/tape model, gradient storage, reverse mode, forward-mode foundations, gradient accumulation, custom operation registration, finite-difference gradient checks and explicit graph/tensor lifetime contracts.

- [x] P02-001 Specify graph node, operation context, saved tensor and graph lifetime contracts ([Autograd API](../../public/api/AUTOGRAD_API.md), [core contracts](../../public/guides/CORE_CONTRACTS.md#automatic-differentiation)).
- [x] P02-002 Implement gradient state and parameter requires-grad semantics (Tape.NewVariable, Variable.RequiresGrad, Variable.Grad).
- [x] P02-003 Implement reverse-mode graph recording and topological backward traversal (Tape.Apply, Tape.Backward, Tape.BackwardWithGradient).
- [x] P02-004 Implement gradient accumulation, zeroing, retention and release behavior (ZeroGrad, Tape lifecycle and transactional gradient commit).
- [x] P02-005 Implement backward rules for core differentiable tensor operations (float32/float64 Add, Mul, Sum).
- [x] P02-006 Add custom operation/gradient registration with validation (RegisterOperation, VJP result validation and callback ownership rules).
- [x] P02-007 Add forward-mode differentiation foundations where API semantics are clear (Tape.JVP, optional per-operation Forward rule).
- [x] P02-008 Implement finite-difference gradient checker with dtype-aware tolerances (CheckGradient, bounded to 256 elements by default).
- [x] P02-009 Test repeated backward, graph release, shared subgraphs and cancellation ([autograd tests](../../../src/autograd/)).
- [x] P02-010 Document gradient lifecycle and unsupported differentiability cases ([Autograd API](../../public/api/AUTOGRAD_API.md)).

**Exit gates:** analytical gradients match finite differences within dtype-aware tolerances; graph values and gradients have explicit ownership and release behavior; repeated backward accumulates; failures and cancellation do not partially commit gradients; callback results are validated; native Windows AMD64/Linux AMD64/Linux ARM64 CI passes.

**Verification:** [Go CI run 45941641390](https://github.com/adhitiad/gotorch/actions/runs/45941641390) passed on the P2 implementation before final documentation updates: gofmt, go list, go test and go vet on all three platforms; Linux race tests on AMD64 and ARM64; Linux AMD64 benchmark smoke. Documentation validation passed on the P2 PR head before the final checklist synchronization.

**Accepted P2 limits:** only float32 and float64 carry gradients; built-in Add/Mul require identical shapes; Sum reduces all elements to a scalar. No broadcasting-gradient reductions, matrix multiplication, convolution, higher-order derivatives, low-precision/complex gradients, activation checkpointing or parallel backward scheduler are claimed. Built-in arithmetic is a Pure Go reference path; the general CPU kernel registry and optimized dispatch belong to P3.

### P3 — CPU Compute

**Purpose:** execute supported tensor operations efficiently while keeping a trusted, portable reference implementation.

**Deliverables:** kernel registry, Pure Go scalar kernels, capability detection, Go SIMD implementations, optional BLAS/LAPACK adapters, dispatch and differential tests. Go 1.27 experimental SIMD is an implementation option, not a stable public API; the scalar fallback remains mandatory. See [CPU Compute Strategy](../../public/guides/CPU_COMPUTE.md) and the [Go AI Ecosystem Guide](../../public/guides/AI_ECOSYSTEM.md).

- [x] `P03-001` Define operation registry and kernel selection metadata.
- [x] `P03-002` Implement Pure Go reference kernels for core unary and binary operations.
- [x] `P03-003` Implement reductions and matrix multiplication reference kernels.
- [x] `P03-004` Define operation/dtype-specific absolute-relative differential tolerances, special-value comparison rules and deterministic reference traversal; add policy tests.
- [x] `P03-005` Implement runtime CPU feature snapshots using `golang.org/x/sys/cpu`, including conservative initialization handling and architecture-specific AVX2/ASIMD/AES flags.
- [x] `P03-006` Add architecture-isolated SIMD kernels with scalar fallback.
- [x] `P03-007` Add optional BLAS adapter behind build/runtime configuration (OpenBLAS CBLAS GEMM; LAPACK routines remain deferred until matching kernel contracts exist).
- [x] `P03-008` Coordinate BLAS thread count with GoTorch execution policy to prevent oversubscription.
- [x] `P03-009` Add differential tests against Pure Go reference for every optimized kernel.
- [x] `P03-010` Benchmark representative shapes, layouts, dtypes and thread counts with `-benchmem`.
- [x] `P03-011` Verify safe dispatch on Windows AMD64, Linux AMD64 and Linux ARM64.

**Current implementation slice:** P03-001 through P03-011 are implemented in `src/compute`: deterministic backend registry, Pure Go scalar elementwise/reduction/matmul kernels, numerical tolerances, runtime CPU feature snapshots, architecture-isolated SIMD, optional OpenBLAS CBLAS GEMM, BLAS thread coordination and differential tests. `NewDefaultCPURegistry` registers an explicitly configured OpenBLAS backend first, an available SIMD backend second, and the mandatory scalar reference backend last. The owning `Registry` exposes `Close()` to stop dispatch and release closable optional backends. OpenBLAS is opt-in at build time (`-tags=gotorch_blas`) and runtime (`GOTORCH_OPENBLAS_LIBRARY` must contain the exact library path); builds without the tag or environment setting stay on the existing portable paths. The adapter supports contiguous rank-2 float32/float64 matmul through SGEMM/DGEMM. `ExecutionPolicy` bounds BLAS threads by GoTorch worker concurrency and the available `GOMAXPROCS` budget, while serializing process-global thread-count changes. SIMD remains separately opt-in with `GOEXPERIMENT=simd`; AMD64 requires AVX2 and ARM64 requires ASIMD. Differential tests compare every enabled optimized kernel (SIMD add/sub/mul and BLAS matmul) against the Pure Go reference using `DefaultTolerance`. The reference path continues to support strided inputs and contiguous outputs. Broadcasting, batched matmul, LAPACK solve/decomposition operations and low-precision/complex arithmetic remain unsupported.

**Verification:** [PR #24 Go CI](https://github.com/adhitiad/gotorch/actions/runs/45950930656) passed gofmt, package listing, normal tests, vet, tagged `gotorch_blas` tests, tagged vet and `CGO_ENABLED=0` tagged tests on Windows AMD64, Linux AMD64 and Linux ARM64. The same run passed SIMD experiment tests/vet on all three targets and Linux race tests plus benchmark smoke. [Documentation validation](https://github.com/adhitiad/gotorch/actions/runs/45950930676) passed. Differential coverage includes float32/float64 SIMD add/sub/mul and float32/float64 OpenBLAS matmul against the Pure Go reference. The OpenBLAS ABI tests use a deterministic mock; loading and exercising a real vendor library remains dependent on an installed OpenBLAS build. P03-010 benchmarks now cover scalar/SIMD elementwise kernels, Pure Go matmul and real OpenBLAS GEMM with allocation and thread-policy measurements. [PR #25 benchmark CI](https://github.com/adhitiad/gotorch/actions/runs/45959364341) passed all seven jobs: normal and SIMD verification on Windows AMD64, Linux AMD64 and Linux ARM64, plus real OpenBLAS performance benchmarks on Linux AMD64. [Documentation validation](https://github.com/adhitiad/gotorch/actions/runs/45959364472) passed. Repeated `-benchmem` runs use three 100 ms samples per case on Linux AMD64; benchmark output and sample interpretation are recorded in `docs/public/guides/CPU_COMPUTE.md`. The real OpenBLAS suite installs and loads the shared library, and tests float32/float64 GEMM at 32, 128 and 256 with Go worker/thread counts 1, 2 and 4. The SIMD CI benchmark also sweeps 16, 31, 32, 33 and 64 elements for add/sub/mul to measure both sides of the 32-element dispatch threshold. P03-011 safe dispatch is verified by the native Windows AMD64, Linux AMD64 and Linux ARM64 matrix, including scalar fallback where SIMD is unavailable. The P3 lifecycle and cutoff follow-up is tracked in the P0–P3 audit review. These are CI-host samples, not portable performance guarantees. GPU and distributed acceleration are not prerequisites for P3.

### P4 — Scheduler & Memory Engine

**Purpose:** control parallel work, allocation pressure and memory lifetime without unbounded goroutines or hidden global tuning.

**Deliverables:** bounded worker pool, chunk scheduler, task cancellation, allocator reuse, workspace/arena facilities, memory accounting and backpressure.

- [x] `P04-001` Define scheduler ownership, task model, queue limits and shutdown lifecycle.
- [x] `P04-002` Implement bounded worker pool and chunked parallel-for primitives.
- [x] `P04-003` Implement cancellation, panic containment policy and task error aggregation.
- [x] `P04-004` Implement allocation reuse/pool with explicit ownership rules.
- [x] `P04-005` Implement workspace and arena lifetime/reset validation.
- [x] `P04-006` Add memory statistics: active, allocated, cached and peak bytes.
- [x] `P04-007` Define nested-parallelism policy across Go workers and BLAS.
- [x] `P04-008` Add race, leak, shutdown, cancellation and stress tests.
- [x] `P04-009` Benchmark scheduler overhead and scaling efficiency.

**Exit gates:** queue and goroutine counts are bounded; cancellation and shutdown are reliable; no reuse before last reference; no race/deadlock/leak regression; memory accounting is meaningful.

**Current implementation slice:** `src/scheduler` provides a fixed-size worker pool, bounded queue, `Submit`/`TrySubmit`/`SubmitWait`, `Future`, `ParallelFor`, cancellation propagation, panic containment, joined chunk errors, operational statistics and idempotent `Close`. Nested submissions and `ParallelFor` calls made with a worker context run inline to prevent pool starvation and deadlock. `scheduler.Policy` uses the same `min(BLASThreads, max(1, GOMAXPROCS/GoWorkers))` formula as `compute.ExecutionPolicy`; `docs/public/guides/CPU_COMPUTE.md` records the shared budget. `src/memory` provides `Pool` as a deterministic `storage.Allocator`, fixed-capacity `Arena`, named `Workspace`, refcounted handles, zeroing before reuse, byte limits, and active/allocated/cached/peak statistics. Arena reset and close reject live handles; a failed workspace close leaves the workspace open for retry.

**Verification:** local runs of `gofmt -l .`, `go test ./... -count=1`, `go vet ./...`, `go test -tags=gotorch_blas ./... -count=1`, `go vet -tags=gotorch_blas ./...`, scheduler/memory benchmark smoke with `-benchmem`, and `CGO_ENABLED=0` cross-builds for Windows AMD64, Linux AMD64 and Linux ARM64 all passed. Race and leak tests are present in `src/scheduler` and `src/memory`; the Windows host has no C compiler, so `go test -race` could not run locally. Linux race execution remains the native CI source of truth for the no-race/no-leak gate.

### P5 — Neural Networks, Transformers & PEFT

**Purpose:** deliver composable model-building and parameter-update APIs on top of Tensor, Autograd and CPU execution.

**Deliverables:** module abstraction, parameters, layers, initializers, losses, optimizers and learning-rate schedules.

- [x] `P05-001` Define Module, Parameter, buffer and state-dictionary contracts.
- [x] `P05-002` Implement module composition, parameter enumeration and train/eval mode.
- [x] `P05-003` Implement Linear and core activations.
- [x] `P05-004` Implement normalization and dropout foundations.
- [x] `P05-005` Implement convolution/pooling foundations with documented supported layouts.
- [x] `P05-006` Implement initialization functions and deterministic RNG injection.
- [x] `P05-007` Implement core loss functions with reduction semantics.
- [x] `P05-008` Implement SGD, momentum and weight decay.
- [x] `P05-009` Implement Adam and AdamW with state serialization.
- [x] `P05-010` Implement learning-rate scheduler interfaces and core schedules.
- [x] `P05-011` Add gradient and optimizer regression tests, including XOR/simple regression.
- [x] `P05-012` Document layer, loss and optimizer semantics.
- [x] `P05-013` Implement transformer primitives: embeddings, positional encoding/RoPE, LayerNorm and RMSNorm.
- [x] `P05-014` Implement attention primitives: MHA/GQA/MQA, causal/padding masks and numerically stable softmax.
- [x] `P05-015` Implement feed-forward/SwiGLU and composable encoder/decoder Transformer blocks with explicit shape/dtype contracts.
- [x] `P05-016` Implement named parameter targeting, freeze/unfreeze and trainable-parameter enumeration for fine-tuning.
- [x] `P05-017` Implement LoRA adapter injection, low-rank A/B parameters, target-module selection and gradient tests.
- [x] `P05-018` Implement adapter state save/load and safe merge/unmerge semantics.
- [x] `P05-019` Specify and prototype additional PEFT methods (IA3 and prompt/prefix tuning); ship only after independent acceptance tests.

**Exit gates:** forward/backward results are correct; optimizer state is serializable; seeded tests are deterministic; training examples converge within stated tolerances. Transformer layers pass shape, numerical and gradient checks against small reference fixtures. LoRA updates only the declared trainable parameters, preserves frozen base weights and round-trips adapter state.

**Current implementation slice:** `src/nn` supplies `Module`, `Parameter`, persistent/non-persistent buffers, fully qualified sorted names, train/eval propagation, a versioned binary `StateDict`, and a `Context` that caches one tape leaf per parameter. Its differential operations cover linear, activations, LayerNorm/RMSNorm, dropout, NCHW Conv2D and pooling, reshape/transpose/matmul helpers, embedding, RoPE and grouped-query attention with additive masks and max-subtracted softmax; MSE and cross-entropy provide the documented reductions. Deterministic seeded initializers are provided. `src/optim` supplies parameter selection by glob, SGD with momentum/Nesterov and coupled decay, Adam/AdamW with decoupled decay and versioned sorted state, and constant/exponential/step/linear/cosine/warmup schedules. `src/transformer` supplies token embedding with persistent RoPE tables, MHA/GQA/MQA, GELU feed-forward and SwiGLU, and composable encoder/decoder blocks and stacks. `src/peft` supplies named targeting, freeze/unfreeze, trainable-parameter enumeration, LoRA with transactional merge/unmerge and adapter state, plus independently tested IA3, prompt tuning and prefix tuning prototypes with explicit contract limits. Semantics are recorded in [`P5_NEURAL_NETWORKS.md`](../../public/api/NEURAL_NETWORKS.md) and [`CORE_CONTRACTS.md`](../../public/guides/CORE_CONTRACTS.md); architectural decisions are in [ADR-0004](../../public/adr/0004-context-and-peft-boundaries.md).

**Verification:** local runs of `gofmt -l .`, `go test ./... -count=1`, `go vet ./...`, `go test -tags=gotorch_blas ./... -count=1`, `go vet -tags=gotorch_blas ./...`, benchmark smoke with `-benchmem`, and `CGO_ENABLED=0` cross-builds for Windows AMD64, Linux AMD64 and Linux ARM64 all passed. Finite-difference checks cover nn operations and optimizer paths; convergence tests cover linear regression and XOR; state round-trips cover `nn.StateDict`, optimizer state and adapters. A batch > 1 scoring-offset bug found during transformer numerical tests was fixed in `src/nn/attention_ops.go` and covered by regression tests in both `src/nn` and `src/transformer`. No P5-specific benchmarks are registered; repository benchmark smoke ran without failures. The Windows host has no C compiler, so `go test -race` could not run locally; Linux native CI remains the race/leak source of truth.

### P6 — Data & Tokenizer Engine

**Purpose:** load, transform, batch and stream datasets with deterministic behavior and bounded concurrency.

**Deliverables:** dataset interfaces, samplers, DataLoader, transforms, batching, prefetch, caching and streaming adapters. Start with streaming JSONL/NDJSON and CSV adapters using the Go standard library; add Parquet and Hugging Face Hub support as optional adapters. See [Go AI Ecosystem Guide](../../public/guides/AI_ECOSYSTEM.md).

- [x] `P06-001` Define Dataset, Sample, Sampler and Batch contracts.
- [x] `P06-002` Implement sequential and random samplers with explicit seeds.
- [x] `P06-003` Implement batching, collate functions and last-batch policies.
- [x] `P06-004` Implement transform composition and validation.
- [x] `P06-005` Implement bounded prefetch workers and cancellation-safe shutdown.
- [x] `P06-006` Implement optional cache and streaming source interfaces.
- [x] `P06-007` Add determinism, worker failure, cancellation and resource-bound tests.
- [x] `P06-008` Benchmark throughput, latency and memory footprint.
- [x] `P06-009` Define Tokenizer/Encoding interfaces with deterministic encode/decode and special-token handling.
- [x] `P06-010` Implement BPE and byte-level BPE tokenization with merge-rank and Unicode edge-case tests.
- [x] `P06-011` Implement WordPiece and SentencePiece/Unigram tokenization behind independent implementations and explicit compatibility fixtures.
- [x] `P06-012` Parse supported tokenizer assets/configuration directly in Go, including vocabulary, merges, added tokens and special-token maps.
- [x] `P06-013` Implement instruction and preference dataset schemas plus SFT/DPO collators, masks and truncation policies.

**Exit gates:** same seed produces documented ordering; errors do not strand workers; memory and worker counts are bounded; throughput benchmarks are reproducible. Tokenizer behavior is verified against checked-in reference vectors and reports unsupported tokenizer features instead of silently degrading.

**Current implementation slice:** `src/data` defines the initial P6 contracts. `Sample` copies its field map on construction, exposes sorted names and borrowed values, and has a valid zero value. `Dataset` is a finite random-access interface with stable `Len`, context-aware `At`, concurrent-reader support and idempotent `Close`. `Sampler` maps an epoch position to a dataset index with no hidden cursor. `SequentialSampler` emits indices in natural order; `RandomSampler` builds one immutable permutation from an explicit seed and a local `math/rand` source, exposes the seed, and never uses the global RNG. Both validate context and position, support zero length, and are safe for concurrent workers. `Batch` pairs samples with source indices, copies both input slices, and exposes only defensive reads. `Batcher` resolves sampler positions with a stateless `KeepLast`/`DropLast` policy and a caller-supplied `CollateFunc`; `DefaultCollate` is the no-op collator. `Transform` is a stateless per-sample mapping; `TransformChain` composes steps with context checks and defensive clones, `RequireFields` validates required fields, and `CollateWithTransform` applies a chain before collation. Errors wrap existing `errs` sentinels and cancellation is returned as `ctx.Err()`, taking precedence over a failing step error. `DataLoader` adds bounded prefetch with a fixed worker count, one reordering dispatcher, explicit channel capacities, and `Close` that cancels and joins every goroutine. `Cache[V]` has a bounded concurrent LRU implementation, while `Source` provides a sequential reader that `NewSourceDataset` can materialize under an explicit sample limit. Contract semantics are recorded in [`P6_DATA_ENGINE.md`](../../public/api/DATA_ENGINE.md), [`CORE_CONTRACTS.md`](../../public/guides/CORE_CONTRACTS.md), [ADR-0005](../../public/adr/0005-data-contract-boundaries.md), [ADR-0006](../../public/adr/0006-prefetch-cache-and-sources.md) and [ADR-0007](../../public/adr/0007-tokenizer-contract-boundaries.md). `data.Tokenizer` maps text to token IDs and back deterministically; `Encoding` holds IDs, tokens, character offsets, and a special-token mask, all defensively copied. `NewByteTokenizer()` is a deterministic reference tokenizer (one ID per byte; BOS/EOS wrapped). `TokenizerFunc` adapts a plain encode/decode pair into a `Tokenizer`. `NewCharLevelBPETokenizer` and `NewByteLevelBPETokenizer` implement BPE with merge-rank training; `Train` builds vocabulary and merge rules deterministically. `data.JSONLSource` and `data.CSVSource` implement streaming JSONL/NDJSON and CSV adapters directly in Go; `NewJSONLSource`/`NewCSVSource` open files, `NewJSONLSourceFromReader`/`NewCSVSourceFromReader` wrap any `io.Reader`, and both integrate with `NewSourceDataset` for bounded materialization into a `Dataset`. `data.TokenizerConfig` loads tokenizer assets directly from files (`vocab.json`/`vocab.txt`, `merges.txt`, `added_tokens.json`, `special_tokens_map.json`, `tokenizer_config.json`); `FromDirectory` and `FromFiles` build configs, `Validate` checks consistency, and lookups (`SpecialTokenID`, `TokenForID`, `IDForToken`, `SortedVocab`) provide bidirectional access. `data.InstructionSample` and `data.PreferenceSample` define SFT and DPO dataset schemas with `NewInstructionSample`/`NewPreferenceSample` validation. `data.InstructionCollate` and `data.DPOCollate` implement SFT/DPO collation with truncation, padding, and loss masks. `data.Truncate`, `data.CausalMask`, `data.BidirectionalMask`, `data.LossMask`, and `data.SortIndices` provide truncation and masking utilities. `data.ValidateSchema` checks required fields per schema. `src/compiler` defines the phase P7 graph IR: `Graph` holds nodes and values with stable, immutable IDs (`NodeID`/`ValueID`), `Node` represents a computation with op type, inputs and outputs, and `Value` carries dtype/shape metadata. `Graph.AddNode`/`AddValue` construct the graph, `Validate` checks index consistency and acyclicity (no cycles), and `Nodes`/`Values` return elements in insertion order. Errors wrap `errs` sentinels (`ErrDuplicateNodeID`, `ErrDuplicateValueID`, `ErrNodeNotFound`, `ErrValueNotFound`, `ErrGraphCycle`, `ErrInvalidGraph`).

**Verification:** local runs of `gofmt -l .`, `go test ./... -count=1`, `go vet ./...`, `go test -tags=gotorch_blas ./... -count=1`, `go vet -tags=gotorch_blas ./...`, benchmark smoke with `-benchmem`, and `CGO_ENABLED=0` cross-builds for Windows AMD64, Linux AMD64 and Linux ARM64 all passed. `src/data` tests cover context and index bounds, cancellation, closed datasets, deterministic sampler positions, concurrent sampler calls, defensive copies, batch validation, and a dataset-to-sampler-to-batch round trip. `P06-002` adds checks for sequential identity ordering, same-seed permutation equality, different-seed ordering differences, permutation coverage, zero-length samplers, nil receivers, and an `int`-overflow length guard that is exercised on 32-bit targets. `P06-003` adds coverage for keep/drop batch counts, partial batches, sampler ordering, custom collate isolation, constructor and runtime validation, cancellation during a read, and concurrent batch construction. `P06-004` covers chain ordering, empty and nil chains, typed-nil transforms, field validation, mid-chain cancellation, and concurrent transform application. `P06-005` verifies ordered batches under out-of-order completion, zero prefetch, empty epochs, constructor bounds, worker failure, blocked-read cancellation, and idempotent close. `P06-006` verifies LRU eviction, cache validation and concurrency, sequential source behavior, bounded materialization, and its integration with the batcher. `P06-007` verifies seed determinism across worker counts, transform and dataset failures, cancellation before and during reads, channel capacities, in-flight bound, maximum concurrent reads, and that no worker remains active after shutdown. `P06-008` registers benchmarks in `src/data/benchmark_test.go` for sampler index lookup, batch construction and read, transform chain apply, cache get/put, batcher pipeline, data loader throughput, sample clone, and new sample construction. All benchmarks report `ns/op`, `MB/s`, `B/op`, and `allocs/op`; throughput benchmarks ran at 2,000,000 iterations without failures. `P06-009` verifies default special IDs, encoding defensive copies and clone independence, byte tokenizer round-trip, empty text, special token lookup, validation (nil/canceled context, nil receiver, unknown ID, out-of-vocab ID), determinism across instances, encode batch, and `TokenizerFunc` construction validation. `P06-010` verifies BPE training and round-trip, determinism across instances, merge-rank ordering, byte-level BPE, Unicode edge cases (accented characters, CJK, emoji, combining marks, ZWJ sequences), empty text, single character, validation (nil/canceled context, nil receiver, untrained tokenizer, unknown ID, vocab too small), encode batch, special tokens, and encoding defensive copies. `P06-011` verifies WordPiece training/round-trip, `##` continuation prefix, longest-match-first segmentation, vocab-with-constructor compatibility, determinism across instances, Unicode edge cases, empty text, validation (nil/canceled context, nil receiver, untrained tokenizer, unknown ID, vocab too small), encode batch, special tokens, and defensive copies. It also verifies Unigram/SentencePiece training/round-trip, `_` word-start prefix, DP segmentation maximizing log probability, `LogProb` accessor, vocab-with-constructor-and-probabilities compatibility, determinism, Unicode edge cases, and the same validation matrix. `P06-012` verifies tokenizer asset parsing: `FromDirectory` and `FromFiles` loading, `vocab.json` (flat and wrapper formats) and `vocab.txt` parsing, `merges.txt` parsing with rank and ID resolution, `added_tokens.json` (list and map formats), `special_tokens_map.json` and `tokenizer_config.json` parsing, `SpecialTokenID`/`TokenForID`/`IDForToken`/`SortedVocab` lookups, `Validate` consistency checks (missing special token, invalid merge ID), nil context/config handling, and validation errors (empty token, negative ID, invalid JSON). `P06-013` verifies instruction/preference schema construction and validation, SFT/DPO collation with truncation/padding/loss masks, causal/bidirectional/loss masks, truncation policies (end/start/none), sort indices, and schema field validation. JSONL/CSV streaming adapters verify basic read, empty lines, quoted fields, missing columns, malformed JSON, nil/canceled context, nil receiver, closed source, empty file, header-only file, and integration with `NewSourceDataset`. `P07-001` verifies graph construction: node/value creation with stable IDs, node lookup, validation of valid graphs, cycle detection, duplicate node/ID rejection, nil graph handling, and sorted ID ordering. `P07-002` verifies graph construction with attributes (AddNodeWithAttrs), sub-graph creation (NewSubGraph/AddNode/Nodes), and input arity validation (placeholder/constant take 0 inputs; add/mul/matmul take 2; relu/output take 1; unknown ops accept any arity). `P07-003` verifies dtype/shape inference: elementwise ops (add/mul) require matching dtype/shape; matmul validates inner-dimension compatibility; relu passes through input dtype/shape; placeholder/output require dtype to be set; InferGraph walks the graph in topological order and AssignInferredOutputs writes inferred dtype/shape back to node outputs. `P07-004` verifies constant folding: add/mul/matmul/relu with constant inputs are folded into constant nodes, results match expected values, constant chains fold correctly; dead-code elimination removes unreachable nodes while preserving output-producing paths; constant folding followed by dead-code elimination leaves only output-producing nodes and their dependencies. `P07-005` verifies fusion rules: Add+Relu→FusedAddRelu, Mul+Add→FusedMulAdd, Add+Add→FusedAddAdd, Mul+Mul→FusedMulMul; operand-fanout validation rejects fusion when an intermediate result has multiple consumers; fused graph passes validation (valid types/shapes, acyclic). `P07-006` verifies bounded prefetch execution: `DataLoader` wraps `Batcher`/`Dataset`/`Sampler` into a bounded-prefetch pipeline with fixed worker count and reordering dispatcher; `BatchIterator` preserves batch-index order; `Close` cancels and joins all goroutines; `Next` returns `io.EOF` at epoch end, `ctx.Err()` on cancellation, or first worker error. `Cache[V]` provides bounded concurrent LRU with `Get`/`Put`/`Delete`/`Len`/`Close`. `Source`/`SliceSource` provide sequential reading; `NewSourceDataset` materializes up to `maxSamples` into a bounded `Dataset`. `Transform` maps samples without mutation; `TransformChain` composes transforms; `CollateWithTransform` applies transforms before collation. `P07-007` verifies memory planning: bounded prefetch channel and ordered channel capacities, bounded in-flight batches, `DataLoader.Close` cancellation and goroutine join, bounded `Cache[V]` LRU eviction, and `MemoryPlan` allocation accounting with per-value allocation ids and live-range bounds. The Windows host has no C compiler, so `go test -race` could not run locally; Linux native CI remains the race source of truth.

### P7 — Compiler & Graph Optimization

**Purpose:** transform validated high-level tensor operations into optimized execution plans without changing numerical semantics beyond documented tolerances.

**Deliverables:** graph IR, type/shape inference, validation, optimization passes, fusion, execution plan and memory plan.

- [x] `P07-001` Define typed graph IR and stable node/value identity.
- [x] `P07-002` Implement graph construction and validation.
- [x] `P07-003` Implement dtype/shape inference and error diagnostics.
- [x] `P07-004` Implement constant folding and dead-code elimination.
- [x] `P07-005` Implement operation fusion with explicit legality rules.
- [x] `P07-006` Implement execution planning and kernel selection.
- [x] `P07-007` Implement memory planning and temporary lifetime reuse.
- [x] `P07-008` Add graph fuzz/property tests and malformed-graph tests.
- [x] `P07-009` Differential-test compiled graph output against eager reference output.
- [x] `P07-010` Benchmark graph compile cost separately from execution cost.

**Exit gates:** invalid graphs are rejected safely; optimized graphs match reference within tolerance; compile/runtime overhead is measured; optimizer passes are individually testable.

### P8 — Training & Inference Runtime

**Purpose:** provide end-to-end model training, evaluation and production inference APIs with reliable checkpoints and sessions.

**Deliverables:** Trainer, evaluation loop, inference sessions, batching, checkpoint/resume, metrics and profiling hooks.

- [x] `P08-001` Define training configuration, callbacks and loop lifecycle.
- [x] `P08-002` Implement train/evaluate loops with loss and metric aggregation.
- [x] `P08-003` Implement optimizer/scheduler integration and gradient clipping.
- [x] `P08-004` Define checkpoint schema and versioning strategy.
- [x] `P08-005` Save/load model, optimizer, scheduler, RNG and progress state atomically.
- [x] `P08-006` Implement resume and interrupted-training recovery.
- [x] `P08-007` Implement inference session lifecycle and safe concurrent request policy.
- [x] `P08-008` Implement batching and request cancellation.
- [x] `P08-009` Add train-save-load-resume-infer integration tests.
- [x] `P08-010` Document serving and training resource requirements.
- [x] `P08-011` Implement autoregressive generation with KV cache, greedy decoding, temperature, top-k/top-p, repetition penalty, stop tokens/sequences and cancellation.
- [x] `P08-012` Implement an SFT trainer for causal language models with masking, optional sequence packing, gradient accumulation and resumable checkpoints.
- [x] `P08-013` Implement DPO training with reference-policy handling, beta configuration, stable loss computation and preference metrics.
- [x] `P08-014` Implement pairwise reward-model training and evaluation with a documented preference-data contract.
- [x] `P08-015` Implement PPO/RLHF as an advanced trainer with clipped objective, value/reward handling, KL control and bounded rollout lifecycle.
- [x] `P08-016` Implement activation/gradient checkpointing and explicit mixed-precision policy hooks where supported.
- [x] `P08-017` Publish small, reproducible Go-only inference, SFT, LoRA and DPO examples with fixture datasets.

**Exit gates:** train/save/load/resume/infer workflow succeeds; corrupted checkpoints fail safely; session concurrency is tested; resource cleanup and cancellation are reliable. Generation tests verify cache/non-cache parity. SFT and DPO recipes run end-to-end on deterministic toy datasets and verify gradients, loss direction and checkpoint resume. PPO is not advertised as supported until its dedicated stability tests pass.

### P9 — Quantization & QLoRA

**Purpose:** reduce memory and improve execution speed while measuring accuracy loss and keeping conversion behavior explicit.

**Deliverables:** FP16/BF16 where practical, INT8/INT4 pathways, calibration, quantized kernels and mixed-precision policies.

- [x] `P09-001` Define quantization schemes, scale/zero-point metadata and rounding policy.
- [x] `P09-002` Implement FP16/BF16 conversion and operation support where practical.
- [x] `P09-003` Implement calibration data collection and observers.
- [x] `P09-004` Implement INT8 quantize/dequantize and supported kernels.
- [x] `P09-005` Implement INT4 packing and kernel path only where benchmarks justify it.
- [x] `P09-006` Implement mixed-precision execution and accumulation policies.
- [x] `P09-007` Add accuracy, saturation, overflow and numerical stability tests.
- [x] `P09-008` Benchmark memory, latency, throughput and accuracy trade-offs.
- [x] `P09-009` Implement blockwise INT8 weight quantization, scale metadata, dequantization and supported quantized matmul kernels.
- [x] `P09-010` Implement blockwise 4-bit NF4 and FP4 formats with packing/unpacking and numerical reference tests.
- [x] `P09-011` Implement double quantization for quantization constants with versioned metadata and error bounds.
- [x] `P09-012` Implement selected 8-bit optimizer-state representations and update rules behind explicit optimizer configuration.
- [x] `P09-013` Integrate quantized frozen base weights with trainable LoRA adapters for QLoRA-style fine-tuning.

**Exit gates:** quantization is explicit and versioned; accuracy impacts are measured; no silent dtype conversion; fallback behavior is defined. Quantized outputs and gradients are checked against high-precision references using documented tolerances. NF4/FP4, double quantization, 8-bit optimizer state and QLoRA are separate support claims and require separate tests.

### P10 — Distributed & Accelerated Runtime

**Purpose:** scale training and compute across processes/nodes while preserving collective correctness, resource bounds and recoverability.

**Deliverables:** coordinator, authenticated workers, transport, collectives, DDP, parameter synchronization, distributed checkpoint and recovery.

- [x] `P10-001` Define coordinator/worker state machine, run IDs, epochs and membership lifecycle.
- [x] `P10-002` Define secure transport, peer authentication and message schema.
- [x] `P10-003` Enforce message, tensor, rank, timeout and resource limits.
- [x] `P10-004` Implement worker registration, heartbeat and membership changes.
- [x] `P10-005` Implement Broadcast and AllReduce with ordering and timeout semantics.
- [x] `P10-006` Implement AllGather and ReduceScatter where required.
- [x] `P10-007` Implement initial data-parallel/DDP training.
- [x] `P10-008` Implement parameter/optimizer synchronization policy.
- [x] `P10-009` Implement consistent distributed checkpoint and restart.
- [x] `P10-010` Test worker crash, partial collective, timeout, duplicate message and network partition.
- [x] `P10-011` Benchmark communication overhead and scaling efficiency separately.
- [x] `P10-012` Define Go-native execution topology, rank/local-rank identity, process launch configuration and environment validation.
- [x] `P10-013` Implement deterministic distributed sampling and data-shard assignment.
- [x] `P10-014` Implement CPU-first multi-process data-parallel training with gradient synchronization and explicit reduction semantics.
- [x] `P10-015` Implement an experimental sharded parameter/optimizer-state strategy with bounded gathering and documented recovery limits.
- [x] `P10-016` Extend checkpoint manifests for world-size, rank, sharding and resumability validation.

**Exit gates:** collectives are correct and ordered; authentication is mandatory; retries are bounded and idempotent where applicable; worker failure and recovery are tested; local operations remain network-free. Single-process and multi-process training produce results within declared tolerances, and distributed state can be validated before resume.

### P11 — Model Interoperability

**Purpose:** exchange models and tensors with established ecosystems using versioned formats and safe parsers.

**Deliverables:** ONNX import/export for declared operator coverage, Safetensors support and a versioned native format.

- [x] `P11-001` Define supported operator and dtype compatibility matrix.
- [x] `P11-002` Implement bounded, validated Safetensors reader/writer.
- [x] `P11-003` Implement native model/checkpoint format versioning and integrity metadata.
- [x] `P11-004` Implement ONNX importer for explicitly listed operators.
- [x] `P11-005` Implement ONNX export for explicitly listed operators.
- [x] `P11-006` Add parity, round-trip, malformed-file and resource-limit tests.
- [x] `P11-007` Document unsupported operators, conversions and compatibility.
- [x] `P11-008` Implement Go-native parsing of supported Hugging Face model configs and generation metadata, then map them to registered GoTorch architectures.
- [x] `P11-009` Implement sharded Safetensors index/weight loading with bounded memory, missing/unexpected-key diagnostics and deterministic mapping.
- [x] `P11-010` Add model compatibility manifests and parity fixtures covering config, tokenizer, weights, dtype and supported inference operations.
- [x] `P11-011` Document direct Go loading/conversion workflows and explicitly unsupported architectures/operators without requiring Python export scripts.

**Exit gates:** format versions are explicit; hostile files cannot trigger unbounded allocation; supported models pass parity tests; unsupported features fail with actionable errors. Model support is reported per architecture and artifact layout; loading a weight file alone does not imply that its architecture or generation path is supported.

### P12 — Ecosystem & Tooling

**Purpose:** make GoTorch discoverable, inspectable, extensible and straightforward to adopt and contribute to.

**Deliverables:** CLI, profiler, registry, extension interfaces, examples, documentation and release tooling.

- [x] `P12-001` Define stable CLI command groups and machine-readable output.
- [x] `P12-002` Implement model inspection and environment diagnostics.
- [x] `P12-003` Implement profiler output for op time, memory and execution plan.
- [x] `P12-004` Define extension/plugin API and versioning/compatibility policy.
- [x] `P12-005` Implement local model registry metadata and artifact verification.
- [x] `P12-006` Publish examples and progressive tutorials for inference, training and distributed use.
- [x] `P12-007` Add contributor onboarding and API documentation checks.
- [x] `P12-008` Add CLI and extension integration tests.

**Exit gates:** developer workflows are reproducible; examples execute in CI; extensions cannot bypass core validation/security policies; documentation matches shipped APIs.

### P13 — Production Readiness

**Purpose:** make supported capabilities safe, stable, measurable and releasable across the declared platform matrix.

**Deliverables:** API stability policy, security review, fuzzing, stress testing, benchmark baselines, observability and release automation.

- [x] `P13-001` Define semantic versioning and public API compatibility policy.
- [x] `P13-002` Add fuzz targets for parsers, shapes, graph validation and serialization.
- [x] `P13-003` Complete threat model and security review for model and distributed boundaries.
- [x] `P13-004` Run long-duration stress tests and resource leak checks.
- [x] `P13-005` Publish reproducible performance baselines for supported hardware.
- [x] `P13-006` Verify Windows AMD64, Linux AMD64 and Linux ARM64 release builds/tests.
- [x] `P13-007` Add release automation, changelog generation and artifact checksums.
- [x] `P13-008` Publish known limitations, support policy and upgrade/migration notes.
- [x] `P13-009` Complete final architecture, dependency-license and supply-chain review.
- [x] `P13-010` Add a local CPU Go app and opt-in tests for LoRA fine-tuning with a free Hugging Face dataset, an Ollama baseline, and clearly labelled Safetensors/tensor/manifest/checksum/bundle exports (`.pt`/`.pth`/`.pkl` are GoTorch bundles or metadata, not `torch.load` compatible). Artifacts live in the Git-ignored `test_cpu/` directory; no public API changed.

**Exit gates:** no unresolved critical/high severity release blockers; required CI passes; supported APIs and limitations are documented; releases are reproducible and artifacts verifiable.

### P14 — Accelerator Backend Contract

**Purpose:** define an optional accelerator boundary for 1.0.0 without changing the CPU-first contract.

**Deliverables:** device/capability contract, tensor placement semantics, backend discovery policy, dtype/operator coverage matrix, fallback and error model, hardware-free contract tests, contract-only parity fixture.

- [x] `P14-001` Define an explicit accelerator device/capability selection API with no implicit device choice.
- [x] `P14-002` Define tensor placement, transfer and ownership semantics with a documented Pure Go fallback.
- [x] `P14-003` Define backend registration and discovery using runtime detection and opt-in build tags; keep vendor SDKs out of the core module.
- [x] `P14-004` Publish the accelerator dtype/operator coverage matrix and numerical parity tolerances against the Pure Go reference.
- [x] `P14-005` Define bounded allocation, timeout, cancellation and error taxonomy for accelerator operations.
- [x] `P14-006` Add hardware-free contract tests that pass with no accelerator present and verify discovery, selection, fallback, cancellation and bounded operation behavior.
- [x] `P14-007` Publish one contract-only `parity-verified` coverage entry backed by the P14-006 parity fixture; do not claim accelerator capability.

**Exit gates:** core builds and tests without any accelerator SDK; no public API change without an ADR; every declared accelerator operation has a documented CPU reference and fallback.

### P15 — Physical GPU Backend

**Purpose:** progress beyond the existing `gpu-reference` host-memory implementation to a real, opt-in physical GPU backend. The current main-branch GPU package and its parity/benchmark evidence do not allocate physical device memory or execute vendor kernels.

**Deliverables:** real device discovery, device allocation, host/device transfer, executable kernels, compiler/runtime/autograd integration, hardware parity and performance evidence.

- [ ] `P15-001` Select and document the first supported GPU vendor/runtime/toolchain and native runner requirements.
- [ ] `P15-002` Implement physical device discovery, explicit device selection, bounded device allocation and ownership/lifetime.
- [ ] `P15-003` Implement host/device transfers, synchronization, cancellation boundaries and device-loss errors.
- [ ] `P15-004` Execute at least elementwise, reduction and matmul kernels on physical device memory; preserve host-reference kernels as a separate test backend.
- [ ] `P15-005` Integrate device kernels with compute registry, compiler lowering, runtime scheduling and declared autograd paths.
- [ ] `P15-006` Publish per-device dtype/operator coverage, numerical parity, native hardware CI and end-to-end benchmark evidence.

**Exit gates:** hardware test proves execution on physical device memory and reports the actual device/runtime. Reference host-buffer results cannot close these tasks. Default core remains buildable without the vendor SDK and retains Pure Go fallback.

### P16 — Physical TPU/NPU Backend Extensions

**Purpose:** progress beyond current TPU/NPU discovery, coverage and placement adapters to at least one real vendor runtime and physical device execution.

**Deliverables:** vendor adapter, physical device discovery, runtime session, memory/transfer, graph lowering, executable kernels, hardware parity and bounded fallback.

- [ ] `P16-001` Select the first TPU or NPU target and document vendor runtime, SDK, driver, device and platform support.
- [ ] `P16-002` Implement explicit physical device discovery, capability query, allocation, transfer, synchronization and cleanup.
- [ ] `P16-003` Implement executable kernels for a declared graph/operator subset on physical hardware.
- [ ] `P16-004` Integrate the selected backend with compiler placement/lowering, runtime execution and explicit CPU fallback.
- [ ] `P16-005` Add hardware integration tests, numerical parity, resource limits, cancellation, timeout and device-loss validation.
- [ ] `P16-006` Publish a per-device/runtime support matrix and reproducible benchmark evidence.

**Exit gates:** adapter registration or capability declarations alone do not complete P16. At least one declared operation must execute on the actual physical device and pass a native hardware test. Unsupported devices remain explicitly unsupported.

### P17 — Physical Accelerator Promotion & Release Integration

**Purpose:** promote real accelerator execution only after P15/P16 hardware evidence exists, without weakening the existing CPU-first release contract.

**Deliverables:** compatibility updates, native hardware CI, hardware-free fallback CI, parity/benchmark evidence, API stability review and release notes for a future compatible release.

- [ ] `P17-001` Update public compatibility matrices and known limitations for every physical accelerator backend promoted from P15/P16. (Terblokir: tidak ada backend yang dipromosikan karena P15/P16 belum selesai — GPU masih host-memory reference dan TPU/NPU tanpa kernel; matriks publik saat ini akurat menyatakan tidak ada eksekusi fisik. Lihat `docs/internal/audit/P17_PROMOTION_READINESS.md` §5.)
- [x] `P17-002` Keep hardware-free CI covering contract, unsupported-path and Pure Go fallback behavior. (Job CI `accel-contract` pada windows/amd64, linux/amd64, linux/arm64 menjalankan test kontrak bertag tpu/npu/gpu tanpa hardware; reproduksi lokal ketiga suite bertag lulus pada host tanpa SDK akselerator; catatan `docs/internal/audit/P17_PROMOTION_READINESS.md`.)
- [ ] `P17-003` Collect reproducible physical-device parity and benchmark evidence for every promoted backend/device/runtime combination. (Terblokir: tidak ada jalur eksekusi fisik di kode untuk diukur — probe OpenCL hanya deteksi dan `Available()` tetap false; bukti dari jalur host-memory tidak akan diklaim sebagai bukti perangkat. Terblokir oleh P15-002…005.)
- [x] `P17-004` Verify Windows AMD64, Linux AMD64 and Linux ARM64 core builds/tests still pass without accelerator SDKs. (Cross-build `CGO_ENABLED=0` ketiga platform lulus; suite penuh lulus native pada Windows AMD64; eksekusi native Linux adalah gerbang CI dan dinyatakan sebagai batas bukti, bukan diklaim dari host ini.)
- [x] `P17-005` Review public API/format/build-tag compatibility and SemVer impact before promotion. (Matriks tag default/gpu/tpu/npu/blas terverifikasi kompilasi; review menemukan dan memperbaiki nilai numerik `BackendRemoteProcess` yang tidak stabil lintas tag — kini 5 pada kedua build karena `BackendKind` terpersistensikan di JSON; perubahan permukaan sejak v1.0.0 seluruhnya aditif kecuali bump versi skema manifest 1→2 yang terdokumentasi dengan v1 tetap terbaca; detail di `docs/internal/audit/P17_PROMOTION_READINESS.md`.)
- [ ] `P17-006` Publish release notes with exact supported and unsupported hardware combinations, limitations and migration guidance. (Terblokir oleh P17-001/P17-003: tidak ada promosi untuk diumumkan pada rilis mendatang; tidak ada catatan rilis yang mengklaim dukungan akselerator fisik.)

**Exit gates:** P17 applies to a future capability promotion; it does not retroactively change the already published v1.0.0 release. No physical accelerator claim is made until P15/P16 evidence exists.

### P18 — Go-Native Model Runtime & Quantized Loading

**Purpose:** load, assemble and execute an explicitly supported subset of GGUF and quantized ONNX models using the first-party Go runtime.

**Deliverables:** model lifecycle contracts, bounded GGUF reader, GGML quantized block registry, architecture/tokenizer binding, quantized ONNX QDQ/QOperator execution subset, compatibility manifests and parity fixtures.

- [x] P18-001 Define model artifact, descriptor, manifest, loaded-model and session lifecycle contracts (`src/inference/model_artifact.go`).
- [x] P18-002 Define explicit format, architecture, tokenizer, tensor-type, quantizer, operator and platform compatibility registries (`ggufArchitectureSet` in `src/inference/gguf_model.go`).
- [x] P18-003 Implement bounded GGUF metadata/tensor parsing with version, alignment, offset, count and integrity validation.
- [x] P18-004 Implement a separate GGML block-quantization registry and Pure Go reference decoders/kernels for a declared initial subset.
- [x] P18-005 Assemble at least one declared architecture and bind its named weights and tokenizer (`GGUFModelLoader.Load` → `transformer.DecoderOnlyModel` + `nn.LoadStateDict` + `buildTokenizer`).
- [x] P18-006 Extend ONNX from graph parsing into a closed executable quantized operator subset, starting with tested QDQ semantics (`src/interop/onnx_registry.go`, `src/interop/onnx_execute.go`, `src/interop/onnx_qdq.go`, `src/interop/onnx_qop.go`, `src/interop/onnx_external.go`).
- [x] P18-007 Integrate loaded models with inference sessions, prefill/decode, KV cache, cancellation and streaming (`src/inference/gguf_generate.go` + `cmd/gguf/main.go`).
- [x] P18-008 Add model-level differential/golden tests, parser fuzzing, resource-limit tests and supported-platform evidence (`TestGGUFLoadAndForward` end-to-end load+forward).
- [x] P18-009 Publish per-model and per-quantization compatibility manifests and update known limitations only after verification (`src/inference/gguf_compat.go`, `cmd/gguf manifest`, `docs/public/guides/KNOWN_LIMITATIONS.md`).

**Exit gates:** at least one GGUF model and one quantized ONNX model execute end-to-end for the declared subset; unsupported architectures, operators and tensor types fail explicitly. No external model runtime is a required dependency.

**Evidence (P18-003/P18-004):** Pure Go bounded GGUF reader (versions 2..3, typed metadata, duplicate/overlap/alignment/count validation, split and unregistered-type rejection, on-demand `io.ReaderAt` tensor access) in `src/interop/gguf.go`, plus the separate GGML registry and reference decoders/dot path for `F32`, `F16`, `Q4_0`, `Q4_1`, `Q5_0`, `Q5_1`, `Q8_0`, `Q8_1` in `src/interop/ggml.go`, with byte-level golden, corruption, fuzz-seed, and benchmark coverage in `src/interop/gguf_test.go`. **Evidence (P18-001/P18-002/P18-005/P18-008):** model artifact/descriptor/manifest/loaded-model/session contracts in `src/inference/model_artifact.go`; GGUF architecture registry (`ggufArchitectureSet`) and GGUF model loader with named-weight binding and end-to-end forward execution in `src/inference/gguf_model.go`, covered by `TestGGUFLoadAndForward` (synthetic GGUF load + forward) in `src/inference/gguf_forward_test.go`. **Evidence (P18-006):** closed executable operator registry (`src/interop/onnx_registry.go`) driving `ONNXExecutor`, QDQ QuantizeLinear/DequantizeLinear, selected QOperators (`DynamicQuantizeLinear`, `MatMulInteger`, `QLinearAdd` in `src/interop/onnx_qop.go`), and bounded external tensor data loading with contained path resolution (`src/interop/onnx_external.go`), covered by `onnx_registry_test.go`, `onnx_qop_test.go`, and `onnx_external_test.go`. GPTQ/AWQ/EXL2 Pure Go dequantization is planned in TASK_14 T14.8 and is not claimed.

### P19 — Off-Heap Memory & Model Residency

**Purpose:** extend the existing read-only mmap storage into a correct, budgeted model-residency system without replacing heap-backed storage.

**Deliverables:** independent mapped handles, bounded mapped-file regions, safe release/unmap lifecycle, model-store integration, separate heap/mapped budgets and platform-specific verification.

- [x] P19-001 Audit heap, pool, arena, workspace, mmap, tensor and KV-cache ownership contracts.
- [x] P19-002 Make mapped-storage Retain return independent handles and validate concurrent read/release behavior.
- [x] P19-003 Implement bounded/aligned mapping windows and large-file ReaderAt access.
- [x] P19-004 Define model store/residency lifecycle and map immutable weights without mandatory full-file heap copies. (Kontrak `storage.Residency` + lifecycle sesi/unload GGUF + materialisasi lazy per-parameter dan view packed mapped terverifikasi test; sisa wiring packed ke transformer dan pemicu eviction dari KV tetap dinyatakan di evidence T15.3; lihat `docs/internal/audit/P19_CLOSEOUT.md`.)
- [x] P19-005 Add admission control and budgets for heap, mapped virtual bytes, workspaces, KV cache and request staging.
- [x] P19-006 Integrate storage release with model sessions, queued requests, cancellation and unload.
- [x] P19-007 Add native Windows/Linux tests, race/stress/fuzz coverage and memory benchmarks. (Native Windows AMD64 suite penuh lulus; Linux AMD64+ARM64 native dibuktikan job CI `test` sukses pada run 48221952966; race `CC=gcc` subset storage lulus; fuzz mmap 15s/16k eksekusi tanpa crash; stress dan benchmark memori smoke lulus. Lihat `docs/internal/audit/P19_CLOSEOUT.md`.)
- [x] P19-008 Document OS paging, resource accounting, fallback behavior and platform limitations. (`MEMORY_MODEL.md` dilengkapi truncation/deletion/sharing per platform dan akuntansi `mapped_virtual` vs heap; `KNOWN_LIMITATIONS.md` diperbarui dari stale — klaim lazy/eviction lama dan status emulasi ARM64 dikoreksi ke bukti CI native.)

**Exit gates:** mapped storage meets the Storage ownership contract, no use-after-unmap is possible through public APIs, and memory accounting does not misreport mapped virtual bytes as resident RAM.

### P20 — Agent Workflow & RAG Engine

**Purpose:** provide a bounded, auditable, Go-native workflow engine for model/tool orchestration and retrieval-grounded applications.

**Deliverables:** typed workflow DAG, run-state/checkpoint lifecycle, scoped tool registry, document ingestion, embedding contract, exact vector reference index, permission-filtered retrieval and provenance citations.

- [x] P20-001 Define workflow graph, typed node inputs/outputs, validation, versioning and deterministic execution order.
- [x] P20-002 Implement bounded run state, cancellation, step/token/time/concurrency budgets and resumable checkpoints.
- [x] P20-003 Define tool schemas, capability scopes, allowlists, timeout, output limits and retry/idempotency policies.
- [x] P20-004 Implement versioned document/source/chunk/provenance contracts and bounded text/Markdown ingestion.
- [x] P20-005 Define embedding and vector-store contracts with a Pure Go exact-search reference implementation.
- [x] P20-006 Implement top-k retrieval, metadata/tenant filtering, optional reranking and source-span preservation.
- [x] P20-007 Add grounded answer assembly, citations, prompt-injection tests and retrieval/answer evaluation fixtures.
- [x] P20-008 Publish runnable local workflow and RAG examples with safe observability and redaction.

**Exit gates:** a local workflow and RAG example run without a mandatory hosted orchestrator, enforce tool/retrieval permissions, obey budgets and preserve auditable source provenance.

### P21 — Distributed Inference Gateway

**Purpose:** expose supported GoTorch models through a local-first serving gateway that can route requests to compatible model workers.

**Deliverables:** versioned HTTP API, SSE streaming, worker capability directory, bounded request queues, local/remote routing, client and worker authentication, backpressure and multi-node evidence.

- [x] P21-001 Define gateway topology, control/data-plane boundaries, API version and support subset.
- [x] P21-002 Implement bounded model, chat and embedding endpoint subsets plus health/readiness endpoints.
- [x] P21-003 Implement SSE streaming, request IDs, deadlines, cancellation and disconnect cleanup.
- [x] P21-004 Define worker registration, heartbeat, model capability advertisement and readiness state.
- [x] P21-005 Implement local-first routing, compatible worker selection, admission control and bounded queues.
- [x] P21-006 Add compatible batching, drain/shutdown and explicit retry/idempotency policies.
- [x] P21-007 Enforce client/worker auth, TLS/mTLS, tenant isolation, rate limits and redacted audit events.
- [ ] P21-008 Test multi-process and separate-host multi-machine topologies independently and publish the verified support boundary. (Bukti multi-proses loopback + lintas-OS Windows↔guest WSL2 terverifikasi sesi 2026-12-09 termasuk node-loss/recovery; mesin fisik terpisah tetap belum dijalankan — batas terpublikasi di usage gateway. Lihat `docs/internal/audit/P21_VERIFICATION.md`.)

**Exit gates:** the gateway serves declared model tasks locally and through verified workers, with bounded traffic, security and cleanup. Loopback tests are not multi-node proof.

### P22 — AI Runtime Integration & Production Qualification

**Purpose:** verify the model runtime, memory residency, agent/RAG engine and gateway as one reproducible system.

**Deliverables:** pinned end-to-end model and corpus fixtures, lifecycle/security/reliability integration tests, retrieval and quantization quality evidence, serving benchmarks and release-readiness report.

- [x] P22-001 Pin reference GGUF (with tokenizer) and quantized ONNX QDQ fixture, document corpus, tool workflow and serving workloads (TASK_18 T18.0).
- [x] P22-002 Verify load/bind/infer/unload with mapped storage, concurrent sessions and memory limits (TASK_18 T18.1).
- [x] P22-003 Verify ingestion/embedding/retrieval/grounded response, source revision and tenant isolation (TASK_18 T18.2).
- [x] P22-004 Verify tool authorization, idempotency, pause/resume and prompt-injection defenses (TASK_18 T18.2).
- [ ] P22-005 Verify local, multi-process and separate-host gateway behavior and failure recovery independently. Local fault-injection terverifikasi (`TestT18GatewayWorkerLoss/NetworkPartition/SlowStream/CorruptedMetadata/QueueSaturation`); bukti multi-proses loopback ada; bukti lintas-OS Windows↔guest WSL2 (chat/stream/embed + node-loss/recovery) terverifikasi sesi 2026-12-09 di `docs/internal/audit/P21_VERIFICATION.md`; separate-host fisik tetap membutuhkan mesin kedua (P21-008).
- [ ] P22-006 Record model quality, retrieval quality, TTFT, decode throughput, latency percentiles, heap, mapped bytes and RSS. Benchmark awal + metadata env ada (`BenchmarkT18GGULoadForward`); kualitas output terkuantisasi ONNX QDQ vs referensi terpin + RAG recall@k/precision@k terverifikasi; metrik sesi 2026-12-09 tercatat di `docs/internal/audit/P22_QUALIFICATION.md` (TTFT p50 0.51ms, mean total 1.84ms, ~2176 tok/s fixture, heap/mapped delta terukur, RSS unavailable di Windows via API); kualitas GGUF terkuantisasi nyata (model terlatih) tetap open karena tidak ada berkas model nyata di lingkungan ini.
- [x] P22-007 Run soak, race, stress, parser fuzz, security and native platform CI checks. (Sesi 2026-12-09: soak gateway 30s/289.200 iterasi tanpa leak goroutine; race `CC=gcc` subset inference/gateway/memory/storage lulus; stress inference+storage lulus; fuzz GGUF 1.24M + manifest 966k eksekusi tanpa crash; suite keamanan gateway lulus; CI native Linux AMD64+ARM64 sukses pada run 48221952966 — kegagalan baseline pada job Windows-gofmt/SIMD di luar cakupan ini dicatat di `docs/internal/audit/P22_QUALIFICATION.md`.)
- [ ] P22-008 Publish support matrices, runnable examples, migration notes and final qualification report. (Laporan readiness P22 + catatan migrasi/SemVer + pointer contoh runnable + matriks kompatibilitas publik per kapabilitas + feed temuan ke TASK_13 ada; laporan kualifikasi final sesi ini di `docs/internal/audit/P22_QUALIFICATION.md` dengan tabel promosi per kapabilitas; sign-off rilis final oleh pemilik masih open dan tidak diklaim dokumen tersebut.)

**Exit gates:** each capability is promoted independently from reproducible correctness, quality, security and operational evidence. The integration phase does not automatically make all experimental subsystems stable.

### P23 — Model Registry & Artifact Supply Chain

**Purpose:** manage model artifacts as immutable, verifiable and capability-aware revisions without requiring a hosted registry.

**Deliverables:** versioned manifests, local-first registry/provider contract, digest and optional signature verification, provenance, bounded imports, compatibility resolution, aliases, rollback and safe retention.

- [x] P23-001 Audit existing registry, model hub, interop, storage and CLI contracts before extending them.
- [x] P23-002 Define a versioned model manifest with architecture, tokenizer, tensor formats, quantization, adapters, requirements, license and provenance.
- [x] P23-003 Define registry/provider contracts and implement a local filesystem reference provider.
- [x] P23-004 Implement digest verification, optional signature/trust policy and auditable provenance.
- [x] P23-005 Implement bounded resumable imports and atomic publication after complete verification.
- [x] P23-006 Resolve immutable revisions against actual runtime and worker capabilities.
- [x] P23-007 Implement aliases, pinning, rollback, retention and reference-safe garbage collection.
- [x] P23-008 Add CLI/API examples, fuzz/security/platform tests and the public artifact compatibility matrix. (Contoh CLI `registry` list/verify/export/import + workflow proses terverifikasi test; fuzz `FuzzParseRegistry` 241.765 eksekusi dan `FuzzParseModelManifest` 965k eksekusi tanpa crash; suite keamanan registry lulus; cross-build tiga platform + bukti native CI; matriks publik diperbarui dari stale — skema v2, impor remote yang sudah ter-wire, conversion report. Lihat `docs/internal/audit/P23_CLOSEOUT.md`.)

**Exit gates:** a local artifact can be imported, verified, resolved, loaded and safely retired; invalid artifacts fail closed and active sessions retain their references.

### P24 — Advanced Inference Scheduling & Optimization

**Purpose:** improve concurrent serving efficiency without weakening model compatibility, reference correctness or bounded resource semantics.

**Deliverables:** typed admission and scheduling, compatibility grouping, fairness, continuous batching, chunked prefill, KV-cache block management, optional prefix reuse and reproducible benchmarks.

- [x] P24-001 Establish baseline workloads and record current single/concurrent request latency, throughput and memory.
- [x] P24-002 Define typed request classes, cost estimates, deadlines, reservations and bounded admission.
- [x] P24-003 Group only requests compatible by immutable model revision, tokenizer, adapter, dtype, quantization and policy.
- [x] P24-004 Implement bounded fair scheduling with aging, priorities and starvation tests.
- [x] P24-005 Implement optional continuous batching and chunked prefill with preserved stream ordering.
- [x] P24-006 Integrate bounded KV-cache block allocation and optional strictly scoped prefix reuse.
- [x] P24-007 Implement cancellation, safe preemption, cleanup and adaptive capacity under pressure.
- [x] P24-008 Run differential correctness, race, overload, long-duration and reproducible performance benchmarks. (Differential chunked-prefill/batch vs referensi, fairness/starvation, overload antrean, soak lifecycle 30s/49.665 iterasi goroutine stabil, race `CC=gcc` subset inference/gateway/generation/scheduler, dan benchmark berbiaya penuh tercatat di `docs/internal/audit/P24_CLOSEOUT.md`; benchmark native hanya Windows AMD64 sesi ini + smoke CI Linux AMD64.)

**Exit gates:** optimizations preserve reference semantics, remain within memory/queue budgets and demonstrate reproducible workload-specific improvements; the local non-batched path remains available.

### P25 — Runtime Observability & Operational Reliability

**Purpose:** make local and distributed runtime behavior diagnosable while protecting user content and bounding telemetry overhead.

**Deliverables:** stable lifecycle events, metrics, distributed traces, redacted structured logs, health/readiness, bounded diagnostics, memory profiling and SLO examples.

- [x] P25-001 Define request/session/model/workflow/worker correlation IDs and stable event/error taxonomy.
- [x] P25-002 Define bounded counters, gauges and histograms with controlled label cardinality.
- [x] P25-003 Instrument model load, prefill/decode, RAG, tools, gateway routing and worker RPC.
- [x] P25-004 Add structured logs with default redaction for prompts, documents, credentials, secrets and tool payloads.
- [x] P25-005 Define liveness/readiness/degraded/draining states and protected diagnostic endpoints.
- [x] P25-006 Report heap, mapped virtual bytes, RSS, KV cache, queues, file descriptors and worker utilization distinctly.
- [x] P25-007 Define reference SLI/SLO and alert examples with optional vendor-neutral exporters.
- [x] P25-008 Test telemetry overhead, exporter failure, redaction, cardinality, shutdown and platform behavior.

**Exit gates:** an operator can trace and diagnose supported local/distributed requests without mandatory hosted telemetry or sensitive payload leakage.

### P26 — Multi-Tenant Governance & Resource Accounting

**Purpose:** enforce trusted identity, authorization, quotas, isolation and auditable usage consistently across runtime and orchestration layers.

**Deliverables:** tenant/principal contracts, deny-by-default policy evaluation, resource budgets, idempotent usage events, cross-layer isolation, scoped credentials and audit records.

- [x] P26-001 Audit identity propagation and define trusted tenant, principal, service and resource-owner contracts. (Contract level: `src/identity` plus audit `docs/internal/audit/TASK_22_AUDIT_T22.0.md`; enforcement wiring at existing boundaries remains T22.4/P26-005.)
- [x] P26-002 Implement versioned deny-by-default authorization policies for artifacts, sessions, documents, tools and workers. (Engine level: `src/authz` with versioned policy, bounded decision cache and cross-tenant gate; boundary wiring remains T22.4/P26-005.)
- [x] P26-003 Enforce per-tenant request, concurrency, token, queue, memory, mapped-storage, KV-cache, document and tool budgets. (`src/quota` engine wired into inference scheduler admission and transactional TASK_15 memory composition; gateway HTTP layer enforces through its tenant limiter with quota-manager unification as follow-up.)
- [x] P26-004 Emit idempotent versioned usage events that distinguish measured, estimated and derived values. (Collector/exporter level: `src/metering` with per-tenant idempotent dedup and provenance-separated bounded aggregates; boundary producers are wired in T22.4.)
- [x] P26-005 Enforce tenant isolation across registry, workflow state, RAG, queues, sessions and all cache layers. (Wired at registry, RAG store/retrieval, workflow resume/checkpoints/tools, generation prefix cache, inference scheduler idempotency/admission, and gateway affinity/idempotency/queue/batcher keys; negative tests per boundary in T22.4 evidence.)
- [x] P26-006 Add scoped service credentials, expiry, rotation and revocation through provider interfaces. (`src/credential` static provider plus `Provider` adapter seam for external secret managers; workflow tool invocation enforces scoped tool/service credentials. Gateway token-store adoption remains follow-up.)
- [x] P26-007 Record integrity-protected authorization, quota, artifact and administrative audit events. (`src/audit` hash-chained bounded store with recorders wired from authz, quota, credential lifecycle, and the gateway audit sink bridge; external head anchoring and persistence remain application duties.)
- [x] P26-008 Test noisy neighbors, quota races, revocation, cache isolation and tenant offboarding. (Adversarial suite incl. end-to-end two-tenant scenario, fuzz targets, fault injection, and the public matrix at `docs/public/guides/TENANT_GOVERNANCE.md`.)

**Exit gates:** protected operations require trusted identity and authorization; hard budgets and isolation pass adversarial tests; accounting does not misrepresent estimates as measured values.

### P27 — Worker Fleet Lifecycle & Deployment Orchestration

**Purpose:** manage GoTorch worker enrollment, desired state, rollout, drain, rollback and recovery through a typed Go-native control plane.

**Deliverables:** fleet topology, secure enrollment, capability/readiness reconciliation, versioned deployment manifests, rolling lifecycle operations, quarantine and separate-host verification.

- [x] P27-001 Define cluster/worker-group topology, desired and observed state, lifecycle states and bounded reconciliation. (Kontrak `src/fleet` schema v1 dengan fencing generation/sequence dan `Plan` deterministik; audit `docs/internal/audit/TASK_23_AUDIT_T23.0.md`.)
- [x] P27-002 Implement authenticated worker bootstrap, enrollment, identity rotation and revocation. (`EnrollmentService` di `src/fleet`: bootstrap config minimal, enrollment lewat `credential.Manager` dengan binding instance/tenant/trust-domain, idempotensi requestID, rotasi anti-overlap, revocation operator, audit tanpa secret; catatan `docs/internal/audit/TASK_23_AUDIT_T23.1.md`.)
- [x] P27-003 Reconcile worker readiness and actual runtime/model capabilities against immutable manifests. (`CapabilityReconciler` di `src/fleet` memakai `registry.ResolveManifest` + pemeriksaan kuantisasi/required-ops/features fleet, readiness empat dimensi, placement berkriteria policy/query, dan ledger karantina rekualifikasi eksplisit; catatan `docs/internal/audit/TASK_23_AUDIT_T23.2.md`.)
- [x] P27-004 Define versioned deployment/configuration manifests with transactional apply and previous-known-good revisions. (`DeploymentManifest` schema v1 + signature Ed25519 atas digest kanonis via `registry.TrustRoot`, preflight platform/API/runtime/resource/model, apply transaksional generation+1 ke desired state, readiness per laporan revisi eksak, rollback ke known-good; catatan `docs/internal/audit/TASK_23_AUDIT_T23.3.md`.)
- [x] P27-005 Implement rolling rollout, admission stop, graceful drain, session cleanup and rollback. (`RolloutCoordinator.Step` dengan batas surge/unavailable per langkah, drain menghentikan admission lebih dulu, timeout drain eksplisit tercatat (`fail_remaining`/`abort_drain`), gerbang `ReleaseResources` sesudah cleanup terkonfirmasi, rollback dari T23.3 tetap menjadi jalur kembali; catatan `docs/internal/audit/TASK_23_AUDIT_T23.4.md`.)
- [x] P27-006 Define failure detection, quarantine, rejoin and bounded recovery without assuming exactly-once delivery. (`ClassifyFailure` crash/slow/partition/unhealthy_model/indeterminate dari bukti observer, eskalasi karantina ambang berurutan + rekualifikasi eksplisit/policy, permit recovery berbudget jendela geser, ledger operasi idempoten ber-testing, checkpoint resume-safe konservatif; catatan `docs/internal/audit/TASK_23_AUDIT_T23.4_T23.5.md`.)
- [x] P27-007 Add authenticated operator API/CLI, audit and control/data-plane separation; prohibit arbitrary remote shell execution. (HTTP `/fleet/v1` terpisah dari data-plane dengan action operator per rute, retire dua-kunci sesudah drain bersih, pemetaan error terpusat, CLI `cmd/fleetctl` token-dari-env tanpa shell remote; catatan `docs/internal/audit/TASK_23_AUDIT_T23.6.md`.)
- [ ] P27-008 Verify enroll, rollout, drain, partition, restart and recovery across separate hosts and publish support boundaries. (Parsial: harness proses-terpisah loopback penuh + harness opt-in dua-host + matriks terbit di `docs/public/guides/FLEET_QUALIFICATION.md`; bukti lintas-OS Windows↔guest WSL2 kini terverifikasi sesi 2026-12-09 — lifecycle enroll/deploy/report/rollback/drain/release/retire + node-loss/recovery controller, lihat `docs/internal/audit/P27_VERIFICATION.md`; bukti mesin fisik terpisah tetap belum dijalankan — item tetap open dan multi-host tidak diklaim.)

**Exit gates:** local operation remains independent of a controller; worker lifecycle is authenticated and auditable; multi-host claims are backed by separate-host test evidence.

### P28 — Polyglot Interoperability & Optional Backend Adapters

**Purpose:** establish versioned, language-neutral artifact and process boundaries for external Python research/training workflows and optional Rust compute adapters without weakening the Go-native core or Pure Go reference path.

**Deliverables:** language responsibility/support matrix, model artifact exchange profiles, typed adapter/worker protocol, Python-produced import fixtures, optional Rust compute worker contract, explicit ownership/resource/security rules, conformance tests and end-to-end benchmarks.

- [x] P28-001 Audit existing interop, model artifact, backend, extension, gateway and worker contracts; map reuse points and gaps. (Catatan `docs/internal/audit/TASK_24_AUDIT_T24.0.md`: empat manifest terpetakan, celah G1–G8 ke subtask pemilik, tanpa abstraksi baru; `ResolveManifest` caps-kosong-lolos dan `BackendKind` enum tertutup dicatat sebagai keputusan T24.1/T24.5.)
- [x] P28-002 Define Go/Python/Rust responsibilities, integration levels, capability/version negotiation and Go-only fallback guarantees. (Paket leaf `src/polyglot`: matriks 10 area `ContractVersion=1` dengan invarian Go-tidak-pernah-unsupported/Python-dan-Rust-tidak-pernah-required, level integrasi tertutup terpisah dari status dukungan, `Negotiate`/`Discover` gagal-tertutup dengan fallback `pure_go`/`fail_closed` eksplisit; verifikasi Go-only `CGO_ENABLED=0`+cross-build+suite penuh; catatan `docs/internal/audit/TASK_24_AUDIT_T24.1.md`.)
- [x] P28-003 Define versioned artifact metadata and supported import/export profiles for architecture, tensors, tokenizer, quantization, adapters and provenance. (`registry.ModelManifest` skema 2: `tensor_schemas`, `operator_requirements` beropset, metadata tokenizer lanjutan, dan `conversion` report; v1 legacy tetap terbaca dan v1+field-baru ditolak; `ResolveManifest` menilai opset gagal-tertutup; impor mempersist `registry-manifest.json`; catatan `docs/internal/audit/TASK_24_AUDIT_T24.2.md`.)
- [x] P28-004 Define authenticated, typed and bounded adapter/worker protocol with deadlines, cancellation, streaming and failure semantics. (Paket `src/adapterproto` protokol v1: framing berbatas + chunking terverifikasi digest, handshake gagal-tertutup dengan callback autentikasi aplikasi, negosiasi advertisement `polyglot`, deadline/cancel/idempotensi-cache/retry-transport/error terstruktur/shutdown eksplisit; tensor strided ditolak v1; catatan `docs/internal/audit/TASK_24_AUDIT_T24.3.md`.)
- [x] P28-005 Publish a reproducible external Python training/export workflow and validate its artifacts through the Go runtime. (Workflow referensi ter-pin di `tools/polyglot-python-export` — CPython 3.14.5, torch 2.15.0, safetensors 0.8.0; fixture MIT `src/registry/testdata/polyglot-python` hasil exporter sungguhan, regenerasi byte-identik terverifikasi; test Go memvalidasi manifest, melaporkan `optimizer_state` yang dibuang produser, dan membaca nilai float32 exact tanpa Python pada jalur manapun; catatan `docs/internal/audit/TASK_24_AUDIT_T24.4.md`.)
- [x] P28-006 Specify and qualify an optional Rust compute adapter only for operations with benchmark-proven end-to-end benefit. (Kontrak `compute.RemoteBackend`/`BackendRemoteProcess` dengan fallback reference; worker Rust std-only proses-terpisah untuk subset tunggal matmul f32 rank-2; benchmark end-to-end tercatat: n=512 Rust ~34–46ms vs direct ~73–84ms (~2x pada sampel berulang), n=256 hanya marginal (~9 vs ~10ms), n=128 lebih lambat; differential vs Pure Go teruji; FFI tidak dikerjakan; catatan `docs/internal/audit/TASK_24_AUDIT_T24.5.md`.)
- [x] P28-007 Define cross-process ownership, memory, resource, tenant-isolation and security boundaries; do not assume zero-copy. (Kepemilikan copy eksplisit per batas artefak/wire/storage dengan tabel di audit; batas resource terinventaris dan ditegakkan sebelum alokasi; tenant/correlation berpropagasi dari observability sebagai atribusi tanpa memberi izin; cache idempotensi terikat identitas+tenant; guard byte-order little-endian; catatan `docs/internal/audit/TASK_24_AUDIT_T24.6.md`.)
- [x] P28-008 Add artifact/protocol conformance, Pure Go differential parity, platform compatibility and full-cost benchmark evidence. (Suite conformance `src/polyglot/conformance_*_test.go` membuktikan rantai artefak→registry→negosiasi→protokol→backend; benchmark terpisah cold-start/handshake/serialisasi/transfer/konkurensi/eksekusi dengan `-benchmem` dan persentil opt-in tercatat; cross-build tiga platform; matriks kompatibilitas terbit di guide polyglot dengan dukungan Rust windows/amd64 yang lebih sempit dinyatakan eksplisit; catatan `docs/internal/audit/TASK_24_AUDIT_T24.7.md`.)

**Exit gates:** Go-only build and supported local CPU execution work without Python or Rust installed; a declared Python-produced artifact is validated without Python at inference time; every optional Rust operation preserves Pure Go fallback and demonstrates end-to-end benefit; interoperability claims are backed by conformance, security and platform evidence.

## 5. Agent handoff protocol

This process is intentionally tool-agnostic. Agents should not maintain separate copies of the roadmap or invent their own phase status.

### Required reading order

For runtime-specific instruction/skill discovery, consult `AGENTS.md`. This does not replace the shared repository rules below.

1. Root `AGENTS.md`.
2. This file: `docs/internal/planning/TASK.md`.
3. Relevant package-level `AGENTS.md`, if any.
4. Relevant `.agent/rules/*.md`.
5. Relevant `.agents/skills/<skill>/SKILL.md`.
6. Architecture/contracts and related ADRs in `docs/`.

### How an agent starts work

1. Identify one unchecked task ID (for example `P01-003`).
2. Check that all dependency phases and required predecessor tasks are complete.
3. Inspect the current branch, worktree/repository state, package API and existing tests before editing.
4. Check GitHub Issues/PRs for another agent already claiming the same task. Do not duplicate active work.
5. Produce a short implementation plan: files, public API impact, tests, risks and acceptance criteria.
6. Work only within the selected task's scope. Do not silently expand into another phase.
7. Add/update tests and documentation with code changes.
8. Run the relevant checks and record exact commands/results.
9. Tick the matching checkbox in this file in the same change, and only after verification. If the completed work has no task ID in this file, append an entry to `TASK.md` instead; do not invent a task ID.
10. Report task ID (or the off-task entry ID), files changed, commit/PR, tests, remaining limitations and next unblocked task.

### Multi-agent coordination rules

- One task ID has one active implementation owner at a time.
- Agents may work in parallel only on non-overlapping tasks with non-overlapping file ownership or agreed interfaces.
- Public API, tensor semantics, storage lifetime, numerical behavior, compiler IR and distributed protocol changes require explicit review/ADR before parallel implementation depends on them.
- Use the [task workflow branch routing](#task-workflow-branch-routing) table: prefer the matching accelerator branch, otherwise `main`. Do not use a feature branch or push destination that conflicts with root `AGENTS.md`.
- Do not push directly to `main` unless the repository owner explicitly authorizes it for that task.
- Do not force-push, rewrite history or overwrite another agent's uncommitted work.
- Never mark a phase complete because a scaffold, interface or placeholder directory exists.
- If instructions disagree, root `AGENTS.md` and explicit user authorization take precedence; document the conflict and do not guess at destructive changes.

### Checklist status meanings

- `[ ]` Not complete or not verified.
- `[x]` Implemented and verified against its acceptance criteria.
- A task in progress remains `[ ]`; record its owner and branch in the associated GitHub issue/PR or implementation note.
- A failed or skipped check is not complete. State it explicitly in the report.
- Phase completion requires every task and phase exit gate to be checked, plus maintainer review for public contracts.

### Off-task work

- Work that does not map to a task ID in this file is recorded in `TASK.md` with date, scope, files, verification and status.
- That log is not a second roadmap: it never changes phase status and never creates implicit task IDs.
- If an off-task item later becomes a canonical task, add the task ID here and mark the off-task entry as superseded by that ID.

---

## 6. Definition of Done

A task is done only when all applicable conditions are true:

- [ ] Implementation is real behavior, not an empty package, TODO-only stub or unsupported claim.
- [ ] Public API and errors are documented; ownership, concurrency, cancellation and numerical behavior are explicit where applicable.
- [ ] Unit and boundary tests cover normal, invalid, zero-size, overflow and failure paths as relevant.
- [ ] Race, fuzz, differential and benchmark checks are added where required by the task.
- [ ] `gofmt`, `go test ./...` and `go vet ./...` pass.
- [ ] Windows AMD64, Linux AMD64 and Linux ARM64 CI checks pass; platform-specific exclusions are explained.
- [ ] Relevant docs, ADRs, examples and this checklist are updated.
- [ ] Review comments are resolved and no secrets/generated artifacts/untracked unrelated changes are included.
- [ ] Commit/PR and verification evidence are recorded.

**Important:** this section is a template for each task, not a global completion stamp. Check these items in a task-specific issue/PR or implementation record; do not check this generic list just because one phase passes.

## 7. Strategic Workstream Documents — TASK_4 to TASK_24

The P0–P28 phase IDs above remain the canonical implementation checklist. TASK_4–TASK_24 are detailed engineering workstreams; they do not replace or renumber P-phase task IDs. Each workstream must map implementation changes back to the relevant P-phase items and keep the status/evidence consistent.

| Workstream | Scope                                                          | Detailed document        | Status                                                                                                                                                     |
| ---------- | -------------------------------------------------------------- | ------------------------ | ---------------------------------------------------------------------------------------------------------------------------------------------------------- |
| TASK_4     | Advanced Tensor & Numerical Computing                          | [TASK_4.md](TASK_4.md)   | Planning complete; implementation gaps remain                                                                                                              |
| TASK_5     | Advanced Compiler & Kernel Engineering                         | [TASK_5.md](TASK_5.md)   | Planning complete; implementation gaps remain                                                                                                              |
| TASK_6     | Transformer, LLM & Multimodal Engine                           | [TASK_6.md](TASK_6.md)   | Planning complete; implementation gaps remain                                                                                                              |
| TASK_7     | Advanced Training & Distributed Learning                       | [TASK_7.md](TASK_7.md)   | Planning complete; production distributed gaps remain                                                                                                      |
| TASK_8     | Data Engine & Dataset Infrastructure                           | [TASK_8.md](TASK_8.md)   | Planning complete; implementation gaps remain                                                                                                              |
| TASK_9     | Production Inference & Deployment                              | [TASK_9.md](TASK_9.md)   | Planning complete; deployment gaps remain                                                                                                                  |
| TASK_10    | Developer Ecosystem & Model Hub                                | [TASK_10.md](TASK_10.md) | Planning complete; ecosystem gaps remain                                                                                                                   |
| TASK_11    | PyTorch Compatibility & Migration                              | [TASK_11.md](TASK_11.md) | Implementation complete for T11.0–T11.7 scope; expansion beyond declared subsets requires new pinned fixtures                                              |
| TASK_12    | Competitive Benchmark & Performance Validation                 | [TASK_12.md](TASK_12.md) | Complete: T12.0–T12.7 done (audit/protocol, microbenchmarks, compiler/execution, training, inference, external comparison, regression policy, reporting); scheduled baselines continue per T12.6 policy |
| TASK_13    | Production Hardening, Governance & Release                     | [TASK_13.md](TASK_13.md) | Planning complete; ongoing hardening remains                                                                                                               |
| TASK_14    | Go-Native Model Runtime & Quantized Artifact Loading           | [TASK_14.md](TASK_14.md) | In progress (T14.0–T14.7 complete in declared subsets: GGUF assembly/generation, closed ONNX registry + QDQ/QOperators + external data, signed-off compatibility manifest)                                                                           |
| TASK_15    | Off-Heap Memory, Mapped Storage & Model Residency              | [TASK_15.md](TASK_15.md) | T15.0–T15.2 selesai; T15.3 parsial (residency+loader GGUF + lazy storage per-parameter/prefetch + kernel packed compute & modul nn.PackedLinear selesai, wiring transformer/loader packed belum; eviction cache sadar-budget+sesi-pin selesai, pemicu lifecycle sesi/KV belum); T15.4 (budget per-model/per-request + queue/bounded + observability + lifecycle/OOM tests + wiring Pool/Arena/Workspace/KV selesai); T15.5 selesai (kontrak mapped weights + cancel/shutdown KV/sesi + test unload-antrean/cancel/retained + benchmark startup/cold/warm/RSS + budget aktivasi nn/CachePolicy.Budget); T15.6 parsial (fuzz+docs+stress soak Windows; native Windows+Linux AMD64 terverifikasi 2026-12-08, ARM64 baru teremulasi qemu — item platform tetap terbuka). Sisa: wiring transformer packed, eviction terpicu sesi/KV, Linux ARM64 native |
| TASK_16    | Agent Workflow & Retrieval-Augmented Generation                | [TASK_16.md](TASK_16.md) | T16.0 audit, T16.1 engine, T16.2 state/checkpoint, T16.3 tool registry/policy selesai; T16.4 selesai (kontrak source/document/revision/chunk/provenance+digest, ingestion text/Markdown terbatas, chunking deterministik berspan, dedup/revisi/delete/re-index); T16.5 selesai (paket src/rag: interface embedding+metadata, exact Pure Go index cosine/dot deterministik, filter metadata, retrieval budgets+reranker; binding embedding lokal TASK_14 menunggu arsitektur encoder yang didukung); T16.6 selesai (Runnable Pipe/Parallel, prompt template, output parser, conversation memory, RAGChain sitasi+abstention, injection berlabel dokumen+tool, metrik kualitas retrieval+fixture, grounding supported/unsupported/abstained, hook validasi jawaban); T16.7 selesai (Engine.Stream+RunStream.Cancel, Definition/Run Inspect bebas payload, event node/budget/terminal/paused, SafeLogLine+redaksi teruji, contoh runnable workflow tool & RAG di cmd/examples, docs usage 4 bahasa) |
| TASK_17    | Distributed Inference Gateway & Serving Control Plane          | [TASK_17.md](TASK_17.md) | T17.0 audit+kontrak selesai; T17.1 selesai (src/gateway: /v1/models, chat+SSE, embeddings subset, health/ready/diagnostics, request ID, limit eksplisit, error terstruktur, adapter TextGenerator/GGUF/rag, cmd/gateway; tetap local-only); T17.2 selesai (Directory: registrasi terautentikasi+terverifikasi, CapabilityDescriptor berversi+digest, lease heartbeat 15s, state loading/ready/draining/unloaded sebagai gerbang readiness terpisah dari liveness, Eligible deterministik); T17.3 selesai (Router: kebijakan local-first/local-only/workers-only/least-loaded, antrean fair berbatas+deadline, reservasi slot/memori, retry/failover+idempotency per operasi, EmbedBatcher, drain/Stop; WorkerExecutor adalah titik adapter, belum protokol antar-proses); T17.4 selesai (streamPipe berbatas+backpressure worker→SSE, propagasi cancel/deadline/disconnect, afinita sesi routing-level tanpa migrasi KV, restart stream hanya dengan izin eksplisit); T17.5 selesai (auth klien scopes+rotasi key, kuota+ACL tenant, auth worker, TLS/mTLS, audit bebas payload, threat model); T17.6 parsial-substansial (metrik router/worker di /diagnostics, protokol worker HTTP + cmd/gateway -worker/TLS, test multi-proses nyata loopback + harness multi-host opt-in yang di-skip tanpa host kedua; P21-008 tetap terbuka); T17.7 didefinisikan sebagai gerbang verifikasi multi-host: harness opt-in diperkuat (chat/stream/embed), mTLS antar-proses loopback terbukti, skrip .github/scripts/gateway-multihost-verify.* ditambahkan — eksekusi host terpisah tetap belum dijalankan di sini, P21-008 tetap terbuka)                                                                                                                 |
| TASK_18    | AI Runtime Integration, Evaluation & Production Qualification  | [TASK_18.md](TASK_18.md) | Planning added; implementation not started                                                                                                                 |
| TASK_19    | Model Registry & Artifact Supply Chain                         | [TASK_19.md](TASK_19.md) | Planning added; implementation not started                                                                                                                 |
| TASK_20    | Advanced Inference Scheduling & Optimization                   | [TASK_20.md](TASK_20.md) | Planning added; implementation not started                                                                                                                 |
| TASK_21    | Runtime Observability & Operational Reliability                | [TASK_21.md](TASK_21.md) | T21.0–T21.7 selesai (T21.0: model korelasi request/session/tenant/model+revision/workflow-run/distributed-run/worker berbatas+tervalidasi, stage lifecycle tertutup, kategori error stabil via errors.Is, propagasi header X-Correlation-Id/X-Request-Id/traceparent W3C v00 lokal tanpa exporter; T21.1: Registry in-process counter/gauge/histogram bertipe, katalog DefaultDefinitions load/queue/prefill/decode/cache/memory/RAG/tool/gateway/worker/workflow, label skema tertutup + nama label identifier/payload terlarang ditolak, batas default 1024 series/256 definisi, exporter opsional PrometheusExporter ke io.Writer aplikasi dan nil no-op; T21.2: Tracer/SpanRecord/MemoryRecorder opt-in, instrumentasi resolve+load GGUF/bundle, tokenize, prefill/decode per forward generation, retrieval RAG (Retriever atau Chain), tool workflow Invoke, gateway route + worker RPC client/server propagasi traceparent lintas proses, deadline/cancelled/durasi tanpa konten; T21.3: Logger/LogRecord terstruktur src/observability (msg stabil, LevelForOutcome, konteks error hanya kategori), RedactRecord default anti-bocor fixture adversarial (prompt/completion/dokumen/kredensial/token/URL/path/nested/bytes/control), AsyncSink berbatas+retensi umur dengan fallback sinkron eksplisit dan kegagalan/panic sink terhitung tanpa memblokir inference, sink JSON/slog, jembatan SpanLogRecorder; T21.4: HealthSnapshot observability dengan sumbu liveness/readiness/degraded/draining terpisah + state/reason turunan, CollectHealth berbatas (workers/queues maks32/sessions/goroutines/FD Linux-vs-unavailable eksplisit/mappings storage/cache), CaptureProfile CPU/heap/goroutine opt-in berbatas, wiring gateway /healthz publik minimal + /readyz state draining/degraded + /diagnostics health + POST /diagnostics/profile scope diagnostics:profile (CPU<=10s, heap, <=16MiB, no-store); T21.5: MemoryProfile observability (heap/RSS/mapped-virtual/virtual-size/KV/workspace dengan provenans measured/estimated/unavailable per komponen, kolektor platform Linux statm + Windows psapi RSS + storage mapped, mapped tidak pernah dilabeli RSS, overhead readmemstats didisclose), MemorySampler berbatas interval eksplisit, TimingSummary dari span (load avg/max, TTFT dari timestamp tokenize/prefill→decode pertama, inter-token dari selang decode), utilisasi worker sesaat active/max di metrik router + statistik embed batcher di diagnostics; T21.6: SLODefinition/EvaluateSLOs observability (error-rate dengan penyebut success+error, latency avg terukur + p95 resolusi bucket dengan exceeds_scale pada overflow, queue saturation, worker availability, memory budget terhadap komponen berprovenans), ReferenceSLOs + ReferenceAlertRules sebagai contoh konfigurasi deployment bukan jaminan, AlertEvaluator pending/firing/resolved sekali per transisi dengan timer For, kontrak exporter vendor-neutral yang ada + WebhookExporter JSON push opsional berbatas payload di samping PrometheusExporter pull, wiring evaluasi SLO/alert opsional di /diagnostics gateway; T21.7: verifikasi overhead/failure/platform (benchmark instrumentasi terukur + audit internal TASK_21_VERIFICATION_T21.7.md, test saturasi antrean/kardinalitas, kegagalan exporter dan panic sink terhitung tanpa merusak eksekusi, SamplingSpanRecorder menegakkan flag sampled, redaksi fixture adversarial, gating akses profil, shutdown menguras log teredaksi, panduan retensi per jenis telemetri di OPERABILITY.md; Windows native + Linux AMD64/ARM64 cross-build terverifikasi lokal, eksekusi native ARM64 tetap gerbang CI); kontrak di OPERABILITY.md); TASK_21 selesai |
| TASK_22    | Multi-Tenant Governance & Resource Accounting                  | [TASK_22.md](TASK_22.md) | Complete (T22.0-T22.7 done: identity/authz/quota/metering/credential/audit engines, cross-layer enforcement, adversarial verification, public governance matrix) |                                                                                                                 |
| TASK_23    | Worker Fleet Lifecycle & Deployment Orchestration              | [TASK_23.md](TASK_23.md) | Planning added; implementation not started                                                                                                                 |
| TASK_24    | Polyglot Interoperability & Optional Backend Adapter Contracts | [TASK_24.md](TASK_24.md) | Complete (T24.0–T24.7 selesai; bukti audit `TASK_24_AUDIT_T24.0.md` s.d. `TASK_24_AUDIT_T24.7.md`) |

### Workstream dependency order

- TASK_4 establishes tensor, dtype, layout, autograd, memory and numerical semantics.
- TASK_5 consumes TASK_4 contracts for graph optimization, lowering, kernel selection, scheduling and compilation.
- TASK_6 builds complete Transformer, LLM and multimodal workflows on TASK_4/TASK_5.
- TASK_8 supplies scalable data and tokenizer infrastructure for model and training workflows.
- TASK_7 builds advanced training and distributed learning on tensor, model and data foundations.
- TASK_9 productizes supported inference into offline and online deployment workflows.
- TASK_10 provides developer APIs, extensions, local/remote model discovery and artifact distribution.
- TASK_11 defines safe compatibility and migration behavior for PyTorch artifacts and workflows.
- TASK_12 measures supported capabilities with fair, reproducible comparisons.
- TASK_13 hardens security, reliability, governance and release operations continuously.
- TASK_14 adds a Go-native executable model runtime with explicit GGUF and quantized ONNX compatibility.
- TASK_15 strengthens mapped storage, off-heap lifecycle, model residency and memory admission.
- TASK_16 composes local model calls and scoped tools into bounded agent/RAG workflows.
- TASK_17 exposes local-first inference and routes requests to authenticated compatible workers.
- TASK_18 validates the initial runtime/orchestration stack and feeds verified evidence into TASK_12/TASK_13.
- TASK_19 manages immutable model artifacts, provenance, compatibility resolution and safe retention.
- TASK_20 advances concurrent serving with bounded fairness, continuous batching and KV-cache management.
- TASK_21 provides privacy-preserving metrics, traces, logs, diagnostics and operational evidence.
- TASK_22 enforces tenant identity, authorization, resource budgets, isolation and usage accounting.
- TASK_23 manages worker enrollment, deployment lifecycle, drain, rollback and fleet recovery.
- TASK_24 defines language-neutral artifact and adapter protocols for external Python workflows and optional Rust compute workers; it preserves Go-native execution and the Pure Go fallback.

These workstreams may proceed in parallel only when their dependency contracts are stable. A new workstream item must not contradict P-phase scope or public compatibility contracts.

---

## 8. Sources of truth

| Concern                                                   | Canonical location                                                                |
| --------------------------------------------------------- | --------------------------------------------------------------------------------- |
| Repository-wide instructions and branch authorization     | `AGENTS.md`                                                                       |
| P0–P28 phase IDs, dependencies, checklists and exit gates | `docs/internal/planning/TASK.md` (this file)                                      |
| Cross-subsystem implementation readiness and release gaps | `docs/internal/planning/TASK_2.md`                                                |
| Advanced subsystem workstreams                            | `docs/internal/planning/TASK_4.md` through `TASK_24.md`                           |
| Public architecture and contracts                         | `docs/public/guides/ARCHITECTURE.md`, `CORE_CONTRACTS.md`, API references         |
| Public support limitations and compatibility              | `docs/public/guides/KNOWN_LIMITATIONS.md`, `API_STABILITY.md`, subsystem matrices |
| Release verification and support policy                   | `docs/public/guides/RELEASE_ENGINEERING.md`, `SUPPORT_POLICY.md`                  |
| CI and native platform verification                       | `.github/workflows/`                                                              |

If another document conflicts with this checklist, update that document or record an ADR. Do not maintain competing task status tables.
