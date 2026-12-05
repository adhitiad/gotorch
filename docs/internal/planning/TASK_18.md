# TASK 18 — AI Runtime Integration, Evaluation & Production Qualification

> **Status:** Planned  
> **Target branch:** main  
> **Target implementation phase:** P22  
> **Dependencies:** TASK_12 benchmark methodology; TASK_13 production hardening; TASK_14 model runtime; TASK_15 memory residency; TASK_16 agent/RAG workflows; TASK_17 inference gateway.

## 1. Objective

Verify that the model runtime, off-heap memory, agent/RAG engine and distributed gateway form one reliable Go-native product. This workstream is an end-to-end qualification gate, not a second implementation of the benchmark program or general production governance in TASK_12/TASK_13.

## 2. Qualification principles

- Each end-to-end scenario starts from a pinned model artifact, configuration and source revision.
- Model correctness and retrieval quality are required before performance comparison.
- Local, multi-process and multi-machine results are separate evidence classes.
- All tests record platform, Go version, CPU, memory, build tags, model revision, quantization and runtime settings.
- A feature remains experimental until its own acceptance criteria and support documentation are met.
- A passing smoke test or successful demo is not enough to promote a capability to supported.

## 3. Work breakdown

### T18.0 — End-to-end reference workload definition

- [ ] Define a small GGUF text-generation fixture with declared architecture and quantization.
- [ ] Define a quantized ONNX fixture covering the first supported QDQ or QOperator subset.
- [ ] Define a versioned document corpus with expected source spans, retrieval results and citation provenance.
- [ ] Define one tool-assisted agent workflow with deterministic mock/tool fixtures.
- [ ] Define a serving workload for local, multi-process and (when available) multi-machine execution.

**Acceptance:** every fixture is pinned, redistributable under its license and accompanied by expected outputs and resource bounds.

### T18.1 — Runtime and memory integration tests

- [ ] Test artifact inspect → load → bind → warm-up → inference → unload.
- [ ] Test mapped weights with cold and warm access, concurrent sessions and bounded materialization.
- [ ] Test cancellation during model load, prefill, decode and model unload.
- [ ] Test KV-cache admission, reuse, eviction and cleanup under a configured budget.
- [ ] Verify no stale storage handle or mapped pointer survives final release.

**Acceptance:** the runtime passes lifecycle, resource-limit, race and cleanup tests without leaks or use-after-release failures.

### T18.2 — Agent and RAG integration tests

- [ ] Test ingestion → chunking → embedding → indexing → retrieval → grounded response.
- [ ] Verify each citation points to the exact source revision and span used by the response.
- [ ] Test tenant filters, document deletion, stale revisions and unauthorized retrieval attempts.
- [ ] Test tool allowlists, idempotency, retries, timeout, output limits and prompt-injection fixtures.
- [ ] Test pause/resume after a completed side effect without repeating that side effect.

**Acceptance:** end-to-end output is auditable, permission-filtered and bounded by the configured workflow budgets.

### T18.3 — Gateway and distributed reliability tests

- [ ] Test local gateway operation with no distributed transport.
- [ ] Test multiple worker processes with routing, backpressure and streaming.
- [ ] Test actual separate-host workers when the multi-machine environment is available.
- [ ] Inject worker loss, network partition, slow streams, corrupted metadata and queue saturation.
- [ ] Verify graceful drain, restart and deterministic resource cleanup.
- [ ] Record whether each result is local, loopback multi-process or separate-host multi-node.

**Acceptance:** each topology has its own reproducible evidence and no stronger topology claim is inferred from a weaker test.

### T18.4 — Quality, performance and operational evaluation

- [ ] Integrate TASK_12 benchmark methodology for load time, TTFT, decode throughput, p50/p95/p99 latency, heap, mapped bytes, RSS and concurrency.
- [ ] Evaluate quantized-model output quality against pinned reference outputs and declared tolerances.
- [ ] Evaluate RAG recall@k, precision@k, ranking, citation coverage and answer grounding.
- [ ] Evaluate gateway throughput, queue wait, overload behavior and worker utilization.
- [ ] Add long-duration tests for goroutine, file descriptor, mapping, cache, worker and request leaks.
- [ ] Publish raw benchmark data and environment metadata; label estimates and unsupported configurations.

**Acceptance:** correctness/quality and resource behavior are reported alongside speed; no unverified performance claims are published.

### T18.5 — Release and support qualification

- [ ] Feed security, reliability, API compatibility and supply-chain findings into TASK_13.
- [ ] Update the public model compatibility matrix and known limitations for each promoted capability.
- [ ] Add runnable examples for local model loading, RAG workflow and gateway serving.
- [ ] Ensure Windows AMD64, Linux AMD64 and Linux ARM64 builds remain available without CGo or vendor inference SDKs.
- [ ] Prepare migration notes and SemVer review for any newly exported API or artifact contract.
- [ ] Publish a release-readiness report listing passed, failed, skipped and unsupported checks.

**Acceptance:** a capability is released only with exact source revision, model fixtures, test evidence, support boundaries and migration notes.

## 4. Dependencies and downstream mapping

P22 maps to TASK_18. It consumes TASK_14–TASK_17 and reuses TASK_12's measurement methodology and TASK_13's security/release process. It is the final integration gate for the Go-native AI Runtime & Orchestration roadmap.

## 5. Definition of Done

- [ ] GGUF and quantized ONNX model paths are verified end-to-end for the declared support subset.
- [ ] Mapped storage and memory budgets are validated under concurrent model sessions.
- [ ] An agent workflow and RAG pipeline produce auditable, permission-scoped results.
- [ ] The gateway serves supported requests with bounded routing, streaming and failure handling.
- [ ] Local, multi-process and multi-machine evidence is explicitly distinguished.
- [ ] Security, benchmark, compatibility, operations and release documents agree with implementation.

**Guardrail:** P22 does not make every experimental subsystem stable. Support status is promoted feature by feature, only from reproducible evidence.
