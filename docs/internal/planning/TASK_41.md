# TASK 41 — GPTQ, AWQ & EXL2 Quantized Artifact Interoperability

> **Status:** Planned — format-specific quantization specification only; full checkpoint execution is not claimed.
> **Target branch:** main
> **Proposed release checkpoint:** v1.2.0 (provisional).
> **Priority:** P1.
> **Dependencies:** TASK_4; TASK_14/T14.8; TASK_28; TASK_30; TASK_32; TASK_36; TASK_38; TASK_39.

## 1. Objective

Extend GoTorch from existing GGUF/GGML and native quantization subsets to additional quantized artifacts, starting with GPTQ, AWQ and EXL2. These require independent metadata, packing, tensor mapping, scale/zero-point semantics and execution compatibility.

GPTQ/AWQ tensors may be stored inside SafeTensors. Storage container and quantization encoding are separate adapter layers. Readable packed tensors do not prove model assembly or execution.

## 2. Ownership and non-duplication

- Reuse src/quantization, src/interop, src/inference and TASK_14 T14.8 components.
- TASK_36 owns GGUF K-quant expansion and direct CPU qualification. Do not recreate Q4_0/Q4_1/Q5_0/Q5_1/Q8_0/Q8_1 or move GGUF K-quant work into this task.
- Separate format parsing, packed-weight storage, reference dequantization, model assembly, optimized kernels and model-quality qualification.
- Pure Go CPU is the mandatory correctness reference. Physical GPU support is not implied.

## 3. Format-specific requirements

| Format | Metadata and semantics to validate |
|---|---|
| GPTQ | Bit width, group size, qweight packing/layout, scales, zero points, g_idx/act-order, symmetry and producer variants |
| AWQ | Bit width, group size, packed weights, scales, zero-point convention, tensor permutation/layout and producer variants |
| EXL2 | Variable-bit allocation, group/block layout, packed data, scales, quantization metadata and producer variants |
| Other methods | Add only with exact specification, reference implementation, fixtures and separate subtask |

## 4. Work breakdown

### T41.0 — Existing quantization and checkpoint audit

- [ ] Audit TASK_14 T14.8, TASK_36, packed-weight paths and src/quantization.
- [ ] Select pinned GPTQ, AWQ and EXL2 fixture revisions with license/provenance.
- [ ] Record architectures, dtypes, group sizes, bit widths and producer conventions in scope.
- [ ] Separate shared primitives from format-specific decoding.

**Acceptance:** plan does not duplicate existing decoders or claim every producer variant.

### T41.1 — Quantized metadata and packed tensor contract

- [ ] Define schema-versioned quantization metadata independent of storage container.
- [ ] Validate bit width, group/block dimensions, scales, zero points, permutation/index tensors, padding and packed byte lengths.
- [ ] Define axis, group mapping, symmetric/asymmetric behavior and rounding.
- [ ] Preserve packed weights and explicit ownership/memory semantics.

**Acceptance:** golden metadata/packing fixtures reject incompatible or malformed variants before allocation.

### T41.2 — GPTQ and AWQ reference decoding

- [ ] Implement bounded Pure Go unpack/dequantization for selected GPTQ/AWQ variants.
- [ ] Differential-test against pinned independent references.
- [ ] Cover edge groups, partial blocks, non-contiguous layouts, zero scales, invalid indices and overflow.
- [ ] Integrate selected variants with canonical adapter registry.

**Acceptance:** packed-byte fixtures and declared numerical tolerances pass; optimized kernel support is not inferred.

### T41.3 — EXL2 reference decoding

- [ ] Implement selected EXL2 variable-bit/group metadata and packed decoding.
- [ ] Prove layout/scale/index semantics against pinned reference.
- [ ] Reject unsupported EXL2 variants explicitly.
- [ ] Test partial blocks, corruption, memory limits and cancellation.

**Acceptance:** declared EXL2 subset loads/dequantizes with parity; unsupported variants are enumerated.

### T41.4 — Model assembly and execution

- [ ] Bind selected GPTQ/AWQ/EXL2 tensors to explicitly supported model architectures.
- [ ] Separate artifact-readable, packed-weight-loaded, model-assembled and forward-executable statuses.
- [ ] Implement only CPU kernels justified by target workload; retain Pure Go correctness reference.
- [ ] Keep dequantized fallback explicit and report memory/performance trade-offs.

**Acceptance:** at least one pinned model per claimed format passes end-to-end load and forward parity before being labelled executable.

### T41.5 — Performance, security and compatibility

- [ ] Add bounded fuzz/regression suites for metadata, packing and checkpoint loading.
- [ ] Benchmark load/decode/matmul via TASK_12; record memory, allocations and model quality.
- [ ] Compare pinned reference runtimes using equivalent weights/precision/workloads.
- [ ] Publish format × architecture × dtype × backend matrix.

**Acceptance:** no blanket GPTQ/AWQ/EXL2 claim; only verified combinations are published.

## 5. Non-goals

- Replacing GGUF or TASK_36 K-quant code.
- Claiming CUDA or another physical accelerator without real kernels/hardware.
- Expanding all quantized models to FP32 by default.
- Treating metadata parsing or dequantization primitives as end-to-end model execution.

## 6. Definition of Done

- [ ] Selected format variants have pinned fixtures and documented specifications.
- [ ] Packed tensors and quantization metadata validate safely.
- [ ] Reference decoding and model assembly are independently tested.
- [ ] Forward execution/performance are claimed only for qualified combinations.
- [ ] TASK_43 matrix links to exact evidence.
