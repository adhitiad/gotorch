# TASK 2 — Cross-Subsystem Implementation Readiness & Production Closure

> **Status:** Planned  
> **Repository:** `github.com/adhitiad/gotorch`  
> **Authoritative branch:** `main`  
> **Baseline:** v1.0.0  
> **Role:** Cross-subsystem engineering checklist. Detailed implementation requirements belong to TASK_4 through TASK_13; phase IDs P0–P17 remain canonical in `TASK.md`.

## 1. Purpose

TASK_2 coordinates work that spans multiple GoTorch subsystems and cannot be safely completed inside a single domain workstream. Its purpose is to ensure that tensor semantics, CPU execution, compiler/runtime, model/data workflows, distributed execution, interoperability, security, verification, and release policy form one consistent product.

TASK_2 is not a second subsystem roadmap and must not duplicate the detailed checklists in TASK_4–TASK_13. It defines cross-cutting gates, integration dependencies, and project-wide exit criteria.

## 2. Main-branch baseline and hard constraints

The current main branch publishes GoTorch v1.0.0 and documents:

- Go-native full-framework scope with a Pure Go CPU correctness path.
- Windows AMD64 as primary platform; Linux AMD64 and Linux ARM64 as compatibility targets.
- Tensor/storage ownership, dtype/shape metadata, views, autograd, NN/optimizer, dataset/prefetch, compiler/pass, runtime and interoperability foundations.
- Optional SIMD (experimental and narrow), optional OpenBLAS (documented CBLAS coverage), and bounded benchmarks.
- Accelerator reference paths: GPU uses host-memory reference kernels; TPU/NPU provide adapter/placement contracts, not physical kernel execution.
- Distributed identity and network collective APIs, with documented limitations distinguishing in-process reference behavior and production multi-host guarantees.
- Bounded Safetensors/native formats and restricted ONNX import/export; Hugging Face mappings are explicitly experimental where documented.
- SemVer, security, supply-chain, release engineering, native CI, and known-limitations documents.

These facts define the starting point, not a blanket statement that every subsystem is production-complete. The specific public compatibility matrix and known limitations control each capability claim.

## 3. Cross-subsystem work breakdown

### C2.0 — Repository and architecture integrity
- [ ] Use `main` as the authoritative branch in accordance with root `AGENTS.md`.
- [ ] Verify that `TASK.md`, `TASK_2.md`, and TASK_4–TASK_13 are present and cross-reference one another correctly.
- [ ] Keep P-phase IDs separate from TASK workstream IDs.
- [ ] Resolve architecture, dependency, package-boundary, and documentation conflicts through a reviewed change or ADR.
- [ ] Verify source paths and Go import boundaries remain consistent with `AGENTS.md`.
- [ ] Prevent stale branch-only planning assumptions from being copied into main without source review.

**Acceptance:** planning hierarchy is consistent and the main branch remains the single source of project state.

### C2.1 — Core correctness and ownership
- [ ] Require TASK_4's numerical and ownership contracts before broadening dependent compiler/model/training operations.
- [ ] Verify checked arithmetic for shape, stride, storage offsets, allocation sizes, and serialization lengths.
- [ ] Require typed errors, context cancellation, bounded resource behavior, and explicit ownership on long-running operations.
- [ ] Require differential tests for every optimized path against the Pure Go reference.
- [ ] Require numerical and gradient parity for every operation advertised as differentiable.
- [ ] Ensure a failed operation does not expose partially committed tensor, gradient, model, or checkpoint state.

**Acceptance:** supported core behavior is deterministic within documented tolerances and safe under failure/cancellation.

### C2.2 — CPU compute and performance
- [ ] Preserve Pure Go as the always-available correctness and portability fallback.
- [ ] Keep SIMD status limited to the actual build/ISA/operation coverage published in current docs.
- [ ] Keep OpenBLAS opt-in and account for CGo, staging copies, ABI limits, and process-global BLAS thread policy.
- [ ] Prohibit "faster" claims unless comparisons use equivalent operations, shapes, dtype, precision, input data, thread settings, and hardware.
- [ ] Require benchmark evidence for each kernel/backend optimization.
- [ ] Coordinate Go worker scheduling with BLAS thread counts to prevent oversubscription.

**Acceptance:** the CPU backend matrix agrees with source, native build tags, differential tests, and reproducible benchmark results.

### C2.3 — Compiler, runtime, and memory integration
- [ ] Require TASK_4 semantic contracts before adding compiler operator schemas or lowering rules.
- [ ] Require TASK_5 graph/pass/kernel/runtime correctness before compiled execution is advertised.
- [ ] Verify graph transformations preserve side effects, aliasing, layout, dtype, and output semantics.
- [ ] Verify execution planner and scheduler use bounded concurrency and resource budgets.
- [ ] Verify memory planner's live ranges and buffer reuse against runtime allocation telemetry.
- [ ] Keep eager/reference execution available for debugging and differential testing.
- [ ] Make compile cache keys and invalidation reflect the graph/compiler/backend/device compatibility contract.

**Acceptance:** compiled execution is end-to-end correct and its performance is measured separately from compile overhead.

### C2.4 — End-to-end model and data workflows
- [ ] Require TASK_6 architecture/tokenizer/weight compatibility before publishing model support.
- [ ] Require TASK_8 dataset schema, loader, collate, and reproducibility contracts before training workflows depend on them.
- [ ] Require TASK_7 checkpoint/resume tests before claiming a training recipe is reproducible.
- [ ] Require TASK_9 full model load/infer/serve evidence before claiming production deployment.
- [ ] Keep model, tokenizer, dataset, checkpoint, and generation metadata versioned and bounded.
- [ ] Distinguish model config parsing, weight loading, model construction, inference, generation, and training as separate support stages.

**Acceptance:** each supported model workflow passes config → tokenizer/data → weight load → execution → output/quality validation on a clean environment.

### C2.5 — Distributed and accelerator boundaries
- [ ] Preserve network-free local tensor operations.
- [ ] Require explicit worker identity, membership, collective ordering, deadlines, bounded payloads, authentication, retries, and failure behavior for distributed APIs.
- [ ] Distinguish in-process collective simulations, loopback multi-process tests, separate-host tests, and production multi-node support.
- [ ] Distinguish accelerator capability/placement metadata, reference host-buffer kernels, and physical hardware execution.
- [ ] Require hardware integration tests before GPU/TPU/NPU execution is marked implemented.
- [ ] Keep core builds independent of CGo/vendor SDKs unless an explicitly optional build tag is used.
- [ ] Require CPU fallback and explicit unsupported diagnostics.

**Acceptance:** distributed and accelerator support statements are scoped to the topology/device actually tested.

### C2.6 — Model interoperability, security, and API compatibility
- [ ] Treat model files, checkpoints, datasets, ONNX graphs, extensions, and remote messages as untrusted inputs.
- [ ] Preserve bounded parsing, path validation, allocation limits, and unsupported-format rejection.
- [ ] Do not add arbitrary pickle deserialization to the GoTorch core.
- [ ] Maintain compatibility matrices for format version, opset, architecture, tokenizer, dtype, operator mapping, and execution stage.
- [ ] Apply public API and schema compatibility rules from `API_STABILITY.md`.
- [ ] Require ADR and migration notes for fundamental public contract changes.

**Acceptance:** external artifacts cannot bypass security limits and compatibility claims are specific, testable, and versioned.

### C2.7 — CI, documentation, benchmark, and release gate
- [ ] Maintain native CI on Windows AMD64, Linux AMD64, and Linux ARM64.
- [ ] Keep formatting, tests, vet, race tests where supported, build tags, examples, and CGO-free core builds in the required verification workflow.
- [ ] Keep hardware-free accelerator contract/fallback tests separate from physical hardware jobs.
- [ ] Run fuzz, stress, security, compatibility, and benchmark checks appropriate to each workstream.
- [ ] Ensure published docs describe current shipped behavior, not intended roadmap behavior.
- [ ] Verify version, changelog, release artifacts, hashes, manifests, and release notes before tagging.
- [ ] Record failed, skipped, and not-applicable checks explicitly.

**Acceptance:** required release checks pass on the tagged commit; the release report lists exact evidence and limitations.

## 4. Mapping to subsystem workstreams

| Cross-subsystem area | Detailed owner documents |
|---|---|
| Tensor semantics, numerics, memory | TASK_4 |
| Compiler, kernels, runtime execution | TASK_5 |
| Transformer, LLM, multimodal | TASK_6 |
| Training, optimizer, distributed learning | TASK_7 |
| Data and datasets | TASK_8 |
| Production inference and deployment | TASK_9 |
| Ecosystem, extensions, model hub | TASK_10 |
| PyTorch migration and compatibility | TASK_11 |
| Competitive measurement | TASK_12 |
| Production hardening, governance, release | TASK_13 |

## 5. Global Definition of Done

A cross-subsystem capability is complete only when:

- [ ] All prerequisite workstreams are implemented and verified for the relevant feature.
- [ ] Public package and API boundaries remain acyclic and consistent with the architecture.
- [ ] Numerical semantics, ownership, memory lifecycle, concurrency, and cancellation are explicit.
- [ ] Failure, timeout, invalid input, and resource-exhaustion paths are tested.
- [ ] Integration tests validate the real cross-package workflow, not only mocks.
- [ ] Native platform CI and relevant build-tag tests pass.
- [ ] Benchmark and compatibility evidence exist where performance or interoperability is claimed.
- [ ] Published documentation and support matrices are synchronized with the implementation.
- [ ] The corresponding P-phase and TASK workstream status is updated only after review.

## 6. Progress tracking

| Cross-cutting gate | Status | Evidence |
|---|---|---|
| C2.0 Repository/architecture integrity | Planned | Main planning index and ADRs |
| C2.1 Core correctness/ownership | Planned | TASK_4 tests and core contracts |
| C2.2 CPU performance | Planned | CPU compute and benchmark reports |
| C2.3 Compiler/runtime integration | Planned | TASK_5 execution and memory evidence |
| C2.4 Model/data workflows | Planned | TASK_6–TASK_9 end-to-end examples |
| C2.5 Distributed/accelerator boundaries | Planned | TASK_7 and P14–P17 hardware evidence |
| C2.6 Interop/security/API compatibility | Planned | TASK_11 and published security/compatibility docs |
| C2.7 CI/documentation/release | Planned | TASK_13 and release verification |

**Guardrail:** TASK_2 is a cross-subsystem quality gate. It does not replace the P0–P17 implementation checklist or the detailed subsystem requirements in TASK_4–TASK_13.
