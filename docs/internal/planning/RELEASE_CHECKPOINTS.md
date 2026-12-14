# GoTorch Release Checkpoints — TASK_3 through TASK_47

> **Status:** Canonical planning map; all future checkpoint versions are proposed targets only (2026-12-10).
> **Current supported module baseline:** v0.2.7 (TASK_25/TASK_26 evidence).
> **Repository development marker:** VERSION=1.0.1-dev; this is not a published supported release.
> **Authority:** this file owns version-to-workstream sequencing only. TASK.md owns P0–P28 phase status; each TASK_N.md owns its detailed scope, status, checklist and evidence; VERSIONING.md owns release-version identity and SemVer policy.

## 1. Rules

1. A checkpoint version is a proposed target, not a tag, published release, schedule commitment or proof of completion.
2. The supported public module release remains v0.2.7. Root VERSION=1.0.1-dev is development metadata. Do not change VERSION, gotorch.Version, Makefile, go.mod, tags, release notes or GitHub Releases from this map.
3. Retracted tags v1.0.0 and v1.0.1 are immutable historical records and must not be reused.
4. SemVer describes compatibility of published APIs and artifacts, not the size of a feature. The proposed minor targets assume backward-compatible additions. Any breaking change requires an explicit API compatibility review and may require a different major-version decision.
5. A task may span multiple checkpoints. Only the listed scope is assigned to a checkpoint; other work in that task remains open or deferred.
6. TASK_3's internal P0–P9 subphases are distinct from canonical TASK.md phases P0–P28.
7. Completed workstreams are inherited foundations. Do not rebuild completed capabilities just to satisfy a later task number.

## 2. Checkpoint overview

| Checkpoint | Proposed target | Product objective | Required evidence |
|---|---|---|---|
| A | v1.1.0 | Go-native LLM and training vertical slice | Pinned real model load, tokenizer parity, decoder execution, SFT/LoRA lifecycle, declared GGUF CPU quantization, fair comparison, security and native CI |
| B | v1.2.0 | Universal model artifact and format interoperability | Format-specific adapters, safe conversion, quantized-format conformance, graph/operator parity and cross-format matrix |
| C | v1.3.0 | Separate-host distributed runtime and fleet qualification | Two or more independent physical hosts, authenticated transport, real collective/inference/fleet recovery tests and reproducible network/failure evidence |
| H | Unscheduled optional track | Physical GPU, TPU and NPU execution | Real device discovery, transfer, kernels, synchronization, numerical parity, native hardware CI and support policy |

The optional hardware track is intentionally not assigned an artificial version. Hardware availability, backend API/ABI compatibility and evidence must determine its release treatment. TASK_44 is likewise not assigned to one checkpoint because its CPU/backend and benchmark evidence spans A/B/C.

## 3. TASK_3–TASK_47 crosswalk

| Task | Canonical scope | Checkpoint assignment | Sequencing and guardrail |
|---|---|---|---|
| TASK_3 | Cross-subsystem readiness: correctness, CPU, compiler, interop, distributed, hardware, integration and release | A: P1–P4/P8; C: P5; cross-release: P0/P9; H: P6–P7 | Split by capability; do not treat the whole document as one indivisible release gate. |
| TASK_4 | Advanced tensor and numerical computing | A | Close remaining declared-scope gaps; do not duplicate tensor semantics in model tasks. |
| TASK_5 | Advanced compiler and kernel engineering | A | Reuse compiler and compute registries; reconcile status/header against evidence before release sign-off. |
| TASK_6 | Neural networks, Transformers and PEFT foundations | A | Supplies model, parameter and transformer primitives used by TASK_32–TASK_35. |
| TASK_7 | Training and distributed-learning foundations | A: supported single-host training; C: production multi-host training | TASK_34 proves one recipe only, not every training algorithm. |
| TASK_8 | Data and dataset infrastructure | A | Reuse dataset, tokenizer, batching and collation contracts. |
| TASK_9 | Production inference and deployment | A: pinned local model inference; C: multi-host serving | Offline inference, in-process inference and online serving retain separate support claims. |
| TASK_10 | Developer ecosystem, CLI and model Hub | A: required local workflows | Remote vendor transports and optional CLI gaps are not blanket release blockers unless advertised. |
| TASK_11 | PyTorch compatibility and migration | A: existing safe boundary; B: extension | Direct arbitrary pickle deserialization remains prohibited in core; conversion is owned by TASK_40. |
| TASK_12 | Competitive benchmark and performance validation | Cross-release gate A/B/C | Reuse the existing benchmark harness; no duplicate benchmark runner in TASK_37 or TASK_43. |
| TASK_13 | Production hardening, security, governance and release | Cross-release gate A/B/C | Security, resource bounds, API policy, platform CI and release evidence apply to every checkpoint. |
| TASK_14 | Go-native model runtime and quantized artifact loading | A: current GGUF/ONNX subset; B: full GPTQ/AWQ/EXL2 integration | T14.8 decoder components do not prove full checkpoint assembly or inference. |
| TASK_15 | Off-heap memory, mapped storage and model residency | Inherited foundation A/B/C | Reuse the lifecycle and budgets; no competing memory manager. |
| TASK_16 | Agent workflow and RAG engine | Inherited foundation A/B/C | Reuse bounded workflows; do not claim in-process tools are OS sandboxes. |
| TASK_17 | Distributed inference gateway | A: local/process serving; C: T17.7 separate-host qualification | Loopback and WSL2 do not qualify physical multi-host operation. |
| TASK_18 | AI runtime integration and production qualification | A: single-host workflow; C: separate-host tests | Separate model-quality evidence from distributed qualification. |
| TASK_19 | Model registry and artifact supply chain | Inherited foundation A; extend in B | New format metadata must bind to TASK_38–TASK_43 evidence. |
| TASK_20 | Advanced inference scheduling and optimization | A: current supported workload and cross-platform evidence | Reuse TASK_12; do not publish unsupported scheduling claims. |
| TASK_21 | Runtime observability and operational reliability | Inherited foundation A/B/C | Carry forward bounded telemetry, redaction and diagnostics. |
| TASK_22 | Multi-tenant governance and resource accounting | Inherited foundation A/B/C | Carry forward identity, policy, quotas, metering and isolation limits. |
| TASK_23 | Worker fleet lifecycle and deployment orchestration | A: declared local/process scope; C: T23.7 | Registration and same-host recovery are not multi-host proof. |
| TASK_24 | Polyglot interoperability and optional backend contracts | Inherited foundation A/B/C | Python/Rust remain optional explicit boundaries, not hidden core dependencies. |
| TASK_25 | Release stabilization and repository consistency | Cross-release gate A/B/C | Tags, signatures, checksums, SBOM/provenance, changelog and docs consistency. |
| TASK_26 | Go module retraction and release metadata reconciliation | A prerequisite | Completed; preserve v0.2.7 resolution and immutable retraction history. |
| TASK_27 | Numerical correctness and autograd conformance | A prerequisite | Completed; new operations require pinned tolerances and regression evidence. |
| TASK_28 | CPU profiling and performance optimization | A prerequisite | Completed only for measured kernels/hosts; no broad performance extrapolation. |
| TASK_29 | Neural-network and Transformer compiler integration | A prerequisite | Completed for declared layer/encoder subset; decoder compilation remains TASK_33. |
| TASK_30 | Incremental LLM inference and real-checkpoint qualification | A prerequisite | Completed for the recorded GGUF workload and tolerance; not universal HF support. |
| TASK_31 | Multi-host distributed runtime and fleet qualification | C | Planned specification; close separate-host security, collective, inference and fleet gates. |
| TASK_32 | Native model checkpoint assembly and loading | A | First HF SafeTensors vertical slice with pinned SmolLM2; T32.1 depends on TASK_38. |
| TASK_33 | Decoder Transformer compiler and runtime integration | A | Depends on TASK_29, TASK_30 and TASK_32; preserve eager fallback and parity gates. |
| TASK_34 | End-to-end native supervised fine-tuning | A | Depends on TASK_27 and TASK_32; reuse TASK_7/TASK_8. |
| TASK_35 | Native LoRA adapter training and lifecycle | A | Depends on TASK_32 and TASK_34; reuse existing PEFT primitives. |
| TASK_36 | GGUF K-quant extension and direct CPU qualification | A | Extend, but do not duplicate, existing Q4_0/Q4_1/Q5_0/Q5_1/Q8_0/Q8_1 paths. |
| TASK_37 | End-to-end integration, competitive validation and v1.1.0 readiness | A final gate | Depends on TASK_32–TASK_36; reuses TASK_12 and compares equivalent supported workloads. |
| TASK_38 | Universal model artifact contract and adapter registry | A: T38.0–T38.5 architecture, security, conformance and thin built-in adapters; B: TASK_39–TASK_43 format expansion | Complete T38.0–T38.5 before TASK_32 T32.1. Contract definition is not universal support beyond the four migrated parsers and their stated subsets. |
| TASK_39 | Tensor storage, container and shard adapters | B | Integrate existing SafeTensors/GGUF/native paths; add only specification-backed formats. |
| TASK_40 | PyTorch and external-framework checkpoint import | B | Explicit trusted conversion only; arbitrary pickle execution in core remains prohibited. |
| TASK_41 | GPTQ/AWQ/EXL2 quantized artifact interoperability | B | Reuse TASK_14/T14.8 and TASK_36; qualify each encoding and producer variant separately. |
| TASK_42 | ONNX and external-framework graph/model exchange | B | Extend TASK_11 by operator/opset parity; reuse TASK_5 compiler and TASK_29/TASK_33. |
| TASK_43 | Universal interoperability conformance and competitive validation | B final gate | Reuse TASK_12/TASK_13/TASK_25/TASK_37; publish an evidence matrix, not blanket compatibility. |
| TASK_44 | Optimized CPU backend competitive qualification, tensor-memory/staging efficiency and real-model runtime performance evidence | Cross-release performance gate A/B/C | Reuse TASK_12 collectors and TASK_28 profiling/optimization; compare Pure Go, SIMD and OpenBLAS separately. Do not create another benchmark system or imply physical hardware/multi-host qualification. |

| TASK_45 | MCP protocol modernization and approved public documentation integration | Cross-release developer-integration workstream | Modernize the existing documentation-only MCP server; no model/runtime execution tools in this task. No release version assigned. |
| TASK_46 | Safe runtime MCP inspection and optional bounded inference access | Cross-release runtime-integration workstream | Depends on TASK_45; default-off, allowlisted model aliases, per-caller authorization and hard resource limits. No state-changing tools or release version assigned. |
| TASK_47 | Read-only observability and monitoring queries through MCP | Cross-release operations-integration workstream | Depends on TASK_21, TASK_45 and TASK_46; reuse existing telemetry contracts, do not create another observability stack. No release version assigned. |
| TASK_48 | PyTorch-parity CPU kernel and inference-overhead qualification (follow-up to TASK_44) | Cross-release performance-gate follow-up | Prove per-workload parity vs pinned PyTorch eager with clean-tree evidence; no version assignment. Proposed, not started. |


## 4. Checkpoint A — proposed v1.1.0

**Product claim:** GoTorch can run a clearly declared first-party Go-native LLM workflow on the supported CPU path and complete a declared SFT/LoRA training subset with reproducible evidence.

Required work:

- Complete TASK_38 T38.0–T38.5 first; freeze artifact identity/detection, adapter lifecycle, canonical model/tensor manifest semantics, per-adapter security/resource budgets, adapter statuses and reusable conformance.
- Complete TASK_32 T32.1–T32.5 with the pinned SmolLM2 SafeTensors model, including exact tokenizer token-ID parity and inference. Do not claim broad Hugging Face coverage.
- Complete TASK_33 decoder compiler integration for the declared operations; preserve eager execution and explainable fallback.
- Complete TASK_34 SFT and TASK_35 LoRA for the qualified architecture/model/dtype/training recipe.
- Complete TASK_36 only for the additional GGUF K-quant formats selected by its own specification; keep existing packed paths unchanged.
- Complete TASK_37 integration and comparison gates against PyTorch, TensorFlow, Candle and Burn using equivalent models, weights, precision, workloads and hardware.
- Close only TASK_3–TASK_14 and TASK_17–TASK_20 gaps that affect the advertised v1.1.0 workflow. Defer unrelated hardware and multi-host work explicitly.
- Pass TASK_13 and TASK_25 security, API, CI, docs, supply-chain and release gates.

Not claimed at this checkpoint: arbitrary .pt/.pth loading, full GPTQ/AWQ/EXL2 support, every Hugging Face architecture/tokenizer, production separate-host execution, physical GPU/TPU/NPU execution, or full PyTorch/TensorFlow API parity.

## 5. Checkpoint B — proposed v1.2.0

**Product claim:** GoTorch provides a common artifact contract with multiple independently qualified storage, checkpoint, graph and quantization adapters.

Required work:

- Complete TASK_39–TASK_42 with exact format specifications, producer versions, fixtures, metadata, architecture mappings and platform scope.
- Treat extensions as hints only. .bin, .ckpt, .pt, .pth and .tensor are ambiguous across producers; content, metadata and a declared adapter must agree.
- Preserve packed quantized weights where possible. Expanding every model to FP32 is not an acceptable default quantized path.
- For pickle-backed PyTorch artifacts, require a user-controlled trusted-source conversion workflow. GoTorch core must not execute arbitrary pickle payloads.
- Extend ONNX only by operator/opset/dtype/shape parity. Graph parsing alone is not execution support.
- Complete TASK_43 matrix and cross-format conformance using TASK_12; measure conversion, load, compile and steady-state costs separately.
- Pass TASK_13/TASK_25 security, release, docs and platform gates.

Not claimed as blanket compatibility: every .bin/.ckpt/.tensor dialect, every quantization scheme, all operators in an external framework, or every graph model.

## 6. Checkpoint C — proposed v1.3.0

**Product claim:** the declared distributed runtime and fleet operate securely between independent physical hosts within a tested topology and failure model.

Required work:

- Complete TASK_31 and related open gates: TASK_17 T17.7, TASK_18 separate-host qualification, TASK_23 T23.7 and TASK_3 P5.
- Verify authenticated worker enrollment, TLS identity, authorization, replay/idempotency, payload bounds, cancellation, timeouts, worker loss, recovery and shutdown.
- Test collectives/distributed training and inference across at least two physically independent hosts; record network, OS, architecture, Go version, topology and test artifacts.
- Demonstrate failure/recovery and rollout/rollback on separate hosts. Loopback, containers, WSL2 or multiple processes on one host do not qualify.
- Publish measured performance/reliability boundaries; do not claim general cluster elasticity or Kubernetes-equivalent orchestration.

## 7. Optional hardware checkpoint H — unscheduled

TASK_3 P6/P7 and TASK.md P15–P17 remain a separate optional hardware track. A physical backend becomes supported only after real device discovery, memory allocation/transfer, kernel execution, synchronization, numerical parity, native hardware CI and vendor/runtime lifecycle evidence. Interfaces, fake backends, host-memory reference kernels and capability flags do not satisfy this gate.

No release version is preassigned. Determine version impact from real compatibility/API/ABI changes and owner approval.

## 8. Dependency order

TASK_38 T38.0–T38.5 -> TASK_32 T32.1–T32.5 -> TASK_33 / TASK_34 -> TASK_35; TASK_36 runs as the parallel GGUF quantization track; TASK_37 is the v1.1.0 integration gate.

TASK_38 -> TASK_39 / TASK_40 / TASK_41 / TASK_42 -> TASK_43 is the v1.2.0 interoperability expansion.

TASK_31 + TASK_17.7 + TASK_18 separate-host work + TASK_23.7 + TASK_3 P5 -> proposed v1.3.0.

TASK_3 P6/P7 + TASK.md P15–P17 -> optional physical hardware track, version unassigned.

TASK_44 is a cross-release evidence workstream rather than a version milestone. It may inform readiness for A/B/C but does not, by itself, close the hardware track, TASK_31 independent-host qualification or TASK_20/P24-008. TASK_48 carries the PyTorch-parity optimization follow-up as a proposed cross-release workstream with no version assignment. T44.0–T44.4 evidence was completed 2026-12-14 at commit `4372b78` (see TASK_44.md); this map entry's assignment is unchanged.

TASK_45–TASK_47 are cross-release developer/runtime integration workstreams with no fixed version assignment. TASK_48 is not allocated because no separate validated scope currently exists; do not create an empty placeholder.

## 9. Definition of Done for this map

- [x] Every TASK_3–TASK_47 is assigned to a checkpoint, cross-release gate, inherited baseline or explicit unscheduled optional track.
- [x] Stable module baseline and development marker are distinguished.
- [x] Task status and evidence are not changed by the version map.
- [x] TASK_32 first SafeTensors vertical slice remains separate from broad format expansion.
- [x] The no-pickle core boundary is preserved.
- [x] Quantized parsing, dequantization, model assembly and execution remain separate gates.
- [x] Multi-host and hardware claims require real host/device evidence.
- [x] Existing benchmark, security and release systems are reused, not duplicated.
