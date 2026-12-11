# TASK 43 — Universal Interoperability Conformance & Competitive Validation

> **Status:** Planned — conformance and release-gate specification only; no universal compatibility or superiority claim is made.
> **Target branch:** main
> **Proposed release checkpoint:** v1.2.0 (provisional).
> **Priority:** P0 — final interoperability release gate.
> **Dependencies:** TASK_12; TASK_13; TASK_25; TASK_37–TASK_42; TASK_19; TASK_24.

## 1. Objective

Prove which combinations of artifact format, architecture, tokenizer, dtype, quantization, backend and platform actually work. TASK_43 is an evidence/conformance layer, not another parser or benchmark implementation.

The comparison targets are PyTorch, TensorFlow, Candle and Burn. Competitive claims must use equivalent supported workloads and reproducible evidence, not the number of adapter names or file suffixes recognized.

## 2. Compatibility dimensions

Every matrix entry records:

- Artifact/container/checkpoint/graph format and producer/version.
- Model architecture/configuration and immutable model revision.
- Tokenizer implementation/version and exact token-ID parity.
- Tensor dtype, layout, tied-weight/alias semantics and conversion behavior.
- Quantization encoding, bit width, group/block size and producer variant.
- Runtime/backend, kernel path, fallback behavior and memory mode.
- OS, CPU architecture, Go toolchain, optional native library and device/driver.
- Support level, known limitation, evidence links and last verified source revision.

## 3. Support levels

| Level | Meaning             | Minimum evidence                                                                     |
| ----- | ------------------- | ------------------------------------------------------------------------------------ |
| L0    | Detected            | Content-first format detection and stable diagnostics                                |
| L1    | Metadata validated  | Schema/version, bounds and manifest tests                                            |
| L2    | Tensor data loaded  | Tensor keys, values, shapes, dtypes and integrity parity                             |
| L3    | Model assembled     | Architecture/config/tokenizer mapping and complete parameter coverage                |
| L4    | Inference executed  | Pinned end-to-end forward/generation fixture                                         |
| L5    | Reference parity    | Logits/task outputs within declared tolerances; required tokenizer IDs match exactly |
| L6    | Optimized execution | Measured backend/kernel path, performance and memory evidence                        |
| L7    | Training compatible | Forward/backward/optimizer/checkpoint/resume parity for declared recipe              |

No format receives one blanket support level if only certain architectures, producers, dtypes or backends pass. Record support per matrix combination. L1 parseability is not L4 model execution.

## 4. Work breakdown

### T43.0 — Matrix schema and evidence model

- [ ] Define a machine-readable compatibility record with stable schema version.
- [ ] Link entries to TASK_38 adapter identity and exact source/fixture revisions.
- [ ] Record support level, evidence, unsupported reason, limitations and review date.
- [ ] Separate measured facts, reference parity, projections and untested combinations.

**Acceptance:** each entry is traceable to tests and immutable artifacts; missing evidence cannot be interpreted as support.

### T43.1 — Cross-format fixture corpus

- [ ] Build a license-reviewed, pinned fixture set for SafeTensors, GGUF, selected NPY/NPZ/raw manifests, converted PyTorch checkpoints, selected ONNX graphs and selected GPTQ/AWQ/EXL2 models.
- [ ] Include malformed, adversarial, truncated, oversized, ambiguous and unsupported variants.
- [ ] Keep large-model fixtures optional/downloadable and small deterministic fixtures in regular CI.
- [ ] Record hashes, producer versions, licenses and source revisions.

**Acceptance:** fixtures are reproducible while regular CI stays bounded in storage and runtime.

### T43.2 — Adapter and model conformance

- [ ] Run TASK_38 adapter lifecycle/security conformance for every registered adapter.
- [ ] Verify tensor key/name/shape/dtype/value parity and tied-weight behavior.
- [ ] Verify tokenizer ID parity, model assembly, inference and training only at levels actually claimed.
- [ ] Run cross-format round-trip tests with explicit lossless/lossy classification and tolerances.

**Acceptance:** each support-level promotion is backed by the corresponding level's tests; failures and unsupported cases are retained.

### T43.3 — Competitive benchmarks and performance evidence

- [ ] Reuse TASK_12 harness, schema, environment metadata and regression policy.
- [ ] Reuse TASK_37's comparison protocol for PyTorch, TensorFlow, Candle and Burn.
- [ ] Match model, weights, precision, tokenizer, batch, sequence, hardware, OS, threads and warm-up.
- [ ] Report conversion, load, compile, prefill, decode, steady-state, memory and quality separately.
- [ ] Publish raw results and failed/unsupported comparisons.
- [ ] Avoid global ranking when only narrow workload/model coverage exists.

**Acceptance:** all public comparisons are reproducible and limited to the exact tested configurations.

### T43.4 — Security, release and documentation gate

- [ ] Verify arbitrary pickle execution has not entered GoTorch core.
- [ ] Run fuzz, resource-limit, corruption, path-traversal and lifecycle regression suites.
- [ ] Run native platform CI and optional backend tests for the exact claimed scope.
- [ ] Update MODEL_INTEROP, KNOWN_LIMITATIONS, registry compatibility metadata and release notes.
- [ ] Require owner/reviewer sign-off for every support-level promotion.

**Acceptance:** TASK_39–TASK_42 claims match the matrix and no unverified format/operator/framework/backend is labelled fully supported.

## 5. Non-goals

- Building another benchmark system or model Hub.
- Ranking GoTorch above PyTorch, TensorFlow, Candle or Burn from incomparable tests.
- Claiming compatibility because a parser opened a file.
- Making external framework runtimes mandatory GoTorch dependencies.

## 6. Definition of Done

- [ ] Versioned evidence-linked matrix covers every claimed adapter/model/backend combination.
- [ ] L0–L7 statuses are independently proven and accurately published.
- [ ] Cross-format value and model parity are tested.
- [ ] Security and resource gates pass.
- [ ] TASK_12/TASK_13/TASK_25 release gates pass for claimed support.
- [ ] Competitive reports include raw data, environment and explicit limitations.
