# GoTorch Roadmap — Phases P0–P28 and Versioned Checkpoints

This file is a compact navigation view, not a second status ledger. The canonical phase checklist, current phase status, dependencies and P0–P28 acceptance items live in [TASK.md](TASK.md). Detailed status and evidence remain in each TASK_N workstream. Proposed version-to-workstream mapping lives in [RELEASE_CHECKPOINTS.md](RELEASE_CHECKPOINTS.md).

## Version baseline

- Latest supported module release recorded by TASK_25/TASK_26: v0.2.7.
- Root VERSION currently contains 1.0.1-dev. This is a development marker, not a published supported release.
- Proposed delivery checkpoints: v1.1.0, v1.2.0 and v1.3.0. They are planning targets only; no release, tag or date is implied.
- The retracted v1.0.0 and retract-only v1.0.1 are immutable historical tags and must not be reused. Follow [VERSIONING.md](../../release/VERSIONING.md).

## Engineering phases

| Phase | Area | Main outcome |
|---|---|---|
| P0 | Foundation | Module conventions, typed contracts, errors, platform policy, CI and agent workflow |
| P1 | Tensor engine | Owned tensors, storage, shape/stride, views and operations |
| P2 | Automatic differentiation | Reverse/forward AD, gradients and graph lifecycle |
| P3 | CPU compute | Pure Go reference kernels, safe SIMD dispatch and optional BLAS/LAPACK |
| P4 | Scheduler and memory | Bounded parallelism, allocator reuse and memory lifetime |
| P5 | Neural networks, Transformers and PEFT | Modules, architectures, parameters, optimizers and adapters |
| P6 | Data and tokenizer engine | Dataset, tokenizer, DataLoader, samplers, collators and streaming |
| P7 | Compiler | Typed graph IR, inference, optimization, fusion and execution planning |
| P8 | Training and inference | Generation, trainers, evaluation, checkpoint and resume |
| P9 | Quantization | Mixed precision, INT8/INT4, NF4/FP4 and low-bit training contracts |
| P10 | Distributed runtime | Launcher, parallelism, sharding, collectives and recovery |
| P11 | Model interoperability | Hugging Face, ONNX, SafeTensors and native formats |
| P12 | Ecosystem and tooling | CLI, profiler, registry, extensions, docs and examples |
| P13 | Production readiness | Security, stress, performance, stability and release governance |
| P14 | Accelerator contract | Device/capability, placement, fallback and parity contracts |
| P15 | Optional GPU | Physical GPU discovery, transfer, kernels and dispatch |
| P16 | Optional TPU/NPU | Physical accelerator adapter paths |
| P17 | Accelerator integration | Hardware-specific support matrix and release evidence |
| P18 | Go-native model runtime | Bounded model readers, assembly and quantized inference subsets |
| P19 | Off-heap memory and residency | Mapped storage lifecycle, memory budgets and model residency |
| P20 | Agent workflows and RAG | Typed workflows, scoped tools, ingestion and retrieval |
| P21 | Distributed inference gateway | Local serving, workers, routing, streaming and multi-host controls |
| P22 | Runtime qualification | End-to-end model, memory, RAG and gateway evidence |
| P23 | Model registry and supply chain | Immutable revisions, manifests, integrity and provenance |
| P24 | Inference scheduling | Admission, batching, prefill, KV cache and scheduling |
| P25 | Observability and reliability | Metrics, traces, redacted logs, diagnostics and SLO evidence |
| P26 | Multi-tenant governance | Identity, policy, quotas, usage metering and isolation |
| P27 | Worker fleet orchestration | Enrollment, desired state, rollout, drain, rollback and recovery |
| P28 | Polyglot interoperability | Language-neutral artifacts and optional isolated adapters |

## Go-native AI capability targets

GoTorch-owned framework implementation, model loading, tokenization, training and runtime orchestration remain Go-native. Python/Rust are permitted only through the explicit optional tool/adapter boundaries already defined by TASK_24; they must not become hidden mandatory dependencies of the supported Go core.

| Capability area | Owning workstreams |
|---|---|
| Tensor and numerical correctness | TASK_3, TASK_4, TASK_27 |
| Compiler and executable NN paths | TASK_3, TASK_5, TASK_29, TASK_33 |
| Transformer and model loading | TASK_6, TASK_11, TASK_14, TASK_30, TASK_32 |
| Training and fine-tuning | TASK_7, TASK_34, TASK_35 |
| Data and tokenization | TASK_6, TASK_8, TASK_32, TASK_34 |
| Quantized inference | TASK_14, TASK_30, TASK_36, TASK_41 |
| Artifact interoperability | TASK_11, TASK_19, TASK_24, TASK_38–TASK_43 |
| Distributed runtime | TASK_3, TASK_17, TASK_18, TASK_23, TASK_31 |
| CPU backend performance and memory efficiency | TASK_12, TASK_28, TASK_44, TASK_48 (proposed) |
| Competitive validation | TASK_12, TASK_27–TASK_30, TASK_37, TASK_43, TASK_44, TASK_48 (proposed) |
| MCP protocol and documentation integration | TASK_45 |
| Safe runtime MCP tools and bounded inference | TASK_45, TASK_46 |
| Runtime observability through MCP | TASK_21, TASK_45, TASK_46, TASK_47 |

## Versioned delivery checkpoints

- **v1.1.0 (proposed):** first fully qualified Go-native LLM and training vertical slice: first SafeTensors model path, decoder execution, SFT/LoRA subset, supported GGUF CPU quantization and competitive validation.
- **v1.2.0 (proposed):** universal artifact and format-interoperability expansion: additional tensor/checkpoint formats, GPTQ/AWQ/EXL2, graph exchange and cross-format conformance.
- **v1.3.0 (proposed):** separate-physical-host distributed runtime and fleet qualification.
- **Optional hardware track:** physical GPU/TPU/NPU execution is intentionally unassigned to a version until hardware, backend kernels and native evidence exist.
- **Cross-release performance qualification:** TASK_44 reuses TASK_12/TASK_28/TASK_37/TASK_43 to qualify Pure Go, SIMD, OpenBLAS, tensor-memory movement and exact model-runtime paths. It has no fixed version assignment and does not close physical hardware or multi-host gates. T44.0–T44.6 evidence is complete (2026-12-14, clean-tree CI green); PyTorch-parity optimization is proposed as TASK_48 (not started).
- **Cross-release MCP integration:** TASK_45 modernizes the existing read-only documentation MCP server; TASK_46 adds a separately controlled runtime surface with default-off bounded inference; TASK_47 exposes read-only runtime observability by reusing TASK_21. These workstreams have no preassigned release version.
- **Task numbering:** TASK_48 is intentionally unassigned until a distinct, source-backed problem and acceptance boundary are established. Do not create an empty placeholder.

See [RELEASE_CHECKPOINTS.md](RELEASE_CHECKPOINTS.md) for the per-task crosswalk, dependency graph and acceptance gates.

## Evidence and claims

A library, interface, parser, metadata field, test double, reference kernel or successful file read does not prove end-to-end model support. Compatibility is declared per architecture, tokenizer, storage format, dtype, quantization scheme, execution backend and platform. Use TASK_43's L0–L7 levels when that matrix is implemented; do not claim those levels are already populated.

A checkpoint is complete only after its code, tests, docs, security review, CI, benchmark and release gates pass. Unsupported cases remain explicitly unsupported; local simulation, projections and untested combinations are not production evidence.
