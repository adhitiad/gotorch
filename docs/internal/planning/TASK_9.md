# TASK 9 — Production Inference & Deployment

> **Status:** Planned
> **Target branch:** `main`
> **Related published contracts:** `docs/public/guides/ARCHITECTURE.md`, `COMPILER.md`, `MODEL_INTEROP.md`, `KNOWN_LIMITATIONS.md`, `API_STABILITY.md`
> **Dependencies:** TASK_4, TASK_5, TASK_6, TASK_8; selected training/checkpoint artifacts from TASK_7.

## 1. Objective

Turn supported GoTorch models into reliable inference applications and services. Provide offline and online execution, model lifecycle, scheduling, batching, observability, and deployment artifacts while preserving a dependency-light Go-native runtime.

The main branch has inference/runtime packages and model execution primitives, but model metadata parsing, a model artifact reader, a reference accelerator adapter, and a model API are not equivalent to a production model-serving system. The actual serving matrix must be audited before any feature is marked implemented.

## 2. Design constraints

- CPU/Pure Go inference remains the mandatory portable fallback.
- Accelerator use requires an executable backend; reference/host-memory paths are never presented as hardware acceleration.
- Model loading and requests are untrusted; enforce limits before allocation.
- Offline inference, in-process inference, and network serving are separate capabilities.
- Runtime concurrency, queues, batching, memory, and cancellation are bounded.
- Deployment binaries should remain compatible with the main platform and release policies.

## 3. Work breakdown

### T9.0 — Inference runtime audit

- [ ] Audit `src/inference`, `src/generation`, `src/runtime`, `src/transformer`, `src/interop`, `src/quantization`, CLI, and current examples.
- [ ] Distinguish primitive forward execution, full model inference, generation, batch inference, and serving API.
- [ ] Inventory model formats and architecture support from compatibility matrices.
- [ ] Record startup, load, first inference, steady-state latency, memory, and concurrency baselines.

**Acceptance:** documented status is based on runnable model workflows.

### T9.1 — Unified model runtime and lifecycle

- [ ] Define load, validate, prepare, warm-up, ready, draining, failed, and closed states.
- [ ] Add explicit model handle/session ownership and safe concurrent calls.
- [ ] Define memory limits, workspace reservation, and model unload.
- [ ] Support context cancellation and bounded execution.
- [ ] Define model version/revision identity and runtime capability snapshot.
- [ ] Add clean shutdown and in-flight request behavior.

**Acceptance:** lifecycle, concurrent execution, cancellation, and unload tests pass without resource leaks.

### T9.2 — Offline inference and generation

- [ ] Complete batch and sequence inference APIs for declared models.
- [ ] Integrate TASK_6 tokenization and generation configuration.
- [ ] Add KV cache integration and clear/reset/eviction policy.
- [ ] Add batch-size/sequence-length limits and explicit output ownership.
- [ ] Add streaming token generation for interactive use.
- [ ] Ensure inference can run without training-only dependencies.

**Acceptance:** clean examples load and run supported models, and output matches reference fixtures.

### T9.3 — Request scheduler and dynamic batching

- [ ] Define request queues, admission control, concurrency, deadlines, and fair scheduling.
- [ ] Implement micro-batching for compatible requests.
- [ ] Add continuous batching only when model/runtime execution supports safe interleaving.
- [ ] Add per-request cancellation, queue timeout, backpressure, and overload rejection.
- [ ] Define priority/fairness policy and maximum wait.
- [ ] Add prefix/KV cache only with bounded capacity and isolation rules.

**Acceptance:** load tests prove queue and memory bounds and no request cross-contamination.

### T9.4 — Quantized and backend-aware serving

- [ ] Integrate TASK_4 quantized tensor semantics and TASK_5 kernel dispatch.
- [ ] Define runtime policy for backend choice, explicit fallback, and unsupported ops.
- [ ] Cache compiled artifacts by model/shape/backend fingerprint.
- [ ] Separate CPU, GPU-reference, and real-device behavior in diagnostics.
- [ ] Add model-quality/performance comparison for quantized variants.

**Acceptance:** no backend or quantization speedup is claimed without actual dispatch and end-to-end evidence.

### T9.5 — Network API and model server

- [ ] Define versioned HTTP/gRPC or other transport API as a separate optional server layer.
- [ ] Add health, readiness, model list, metadata, and inference endpoints.
- [ ] Add request schema validation, payload/response size limits, auth middleware hooks, and rate limiting.
- [ ] Support streaming responses with disconnect cancellation.
- [ ] Add structured logging and request correlation IDs.
- [ ] Keep transport and service wiring outside core tensor/kernel packages.
- [ ] Add OpenAI-compatible chat/completions subset only after generation semantics are stable; publish exact compatibility scope.

**Acceptance:** API contract, security, resource limits, streaming, and compatibility tests pass.

### T9.6 — Packaging and deployment

- [ ] Define model bundle layout: model manifest, weights, tokenizer, versioned config, checksums, and optional compiled cache.
- [ ] Add offline packaging and local deployment with no network required after staging.
- [ ] Provide container images only if reproducible and supported; do not make Docker mandatory for library consumers.
- [ ] Add Windows service/process and Linux service/container deployment guidance.
- [ ] Define environment/config validation and secret handling.
- [ ] Add deployment smoke tests on native platforms.

**Acceptance:** packaged model can be verified and loaded on a clean supported target.

### T9.7 — Observability and operations

- [ ] Expose request count, success/error, queue time, load time, tokens/sec, latency percentiles, memory, and backend dispatch.
- [ ] Add traces for tokenize, prefill, decode, transfer, kernel, and response stages.
- [ ] Ensure logs exclude prompt/output/model secrets by default.
- [ ] Add health-based drain/restart behavior.
- [ ] Document SLO-like operational metrics without inventing guarantees unsupported by tests.

**Acceptance:** runtime behavior is diagnosable and sensitive model/request data is not logged inadvertently.

### T9.8 — Security, compatibility, and release

- [ ] Audit model bundle parsing, path traversal, decompression, file limits, and malicious metadata.
- [ ] Test request flood, oversized input, concurrent close/reload, memory exhaustion, and worker failure.
- [ ] Update support matrix and deployment documentation.
- [ ] Include serving examples and smoke tests in release verification when applicable.

**Acceptance:** deployable paths pass platform, security, stress, and release checks.

## 4. Dependencies and downstream mapping

TASK_9 depends on TASK_4 numerical operations, TASK_5 compiler/runtime plans, TASK_6 complete model workflows, and TASK_8 input pipeline. It produces deployable examples and services for TASK_10 ecosystem and TASK_12 benchmarks.

## 5. Definition of Done

- [ ] At least one complete supported model is packaged and served end-to-end.
- [ ] Request lifecycle, concurrency, cancellation, queue, memory, and unload are tested.
- [ ] API authentication/rate/resource protections are documented and tested.
- [ ] Metrics distinguish model runtime from transport/data overhead.
- [ ] Deployment targets pass native smoke tests.
- [ ] Hardware support statements match physical execution evidence.

## 6. Progress

| Area               | Main baseline                     | Required gap closure                     |
| ------------------ | --------------------------------- | ---------------------------------------- |
| Inference package  | Existing subsystem; scope audit   | Complete model workflow                  |
| Generation         | Primitive/model-dependent support | Full supported decode path and streaming |
| KV cache           | Check source and tests            | Bounded cache and parity                 |
| Batching/scheduler | Partial or missing by model       | Admission control and dynamic batching   |
| Model packaging    | Native/interoperability formats   | Signed/verified deployable bundle        |
| API server         | Not assumed                       | Optional production serving layer        |
| Observability      | CLI/profiler foundations          | Request-level service metrics/traces     |

**Guardrail:** an inference library package or model metadata parser is not a production model-serving deployment.
