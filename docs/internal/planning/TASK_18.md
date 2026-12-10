# TASK 18 — AI Runtime Integration, Evaluation & Production Qualification

> **Status:** In progress — only separate-host verification remains open (T18.3 / P22-005). Real quantized GGUF quality evidence and the final owner sign-off closed 2026-12-10, closing P22-006 and P22-008 (see `TASK.md` P22). The T18.4 long-duration soak bullet below remains separately unchecked.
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

- [x] Define a small GGUF text-generation fixture with declared architecture and quantization (`src/inference/t18_integration_test.go`, `buildT18GGUFWithTokenizer`).
- [x] Define a quantized ONNX fixture covering the first supported QDQ subset (`src/inference/t18_onnx_test.go`, `buildT18QDQModelONNX` — QuantizeLinear → DequantizeLinear, opset 13).
- [x] Define a versioned document corpus with expected source spans, retrieval results and citation provenance (`src/rag/t18_integration_test.go`, `newT18DocCorpus`).
- [x] Define one tool-assisted agent workflow with deterministic mock/tool fixtures (`src/workflow/t18_integration_test.go`, `t18ToolFixture`/`t18ToolAgentWorkflow`).
- [x] Define a serving workload for local, multi-process and (when available) multi-machine execution (`src/gateway/t18_integration_test.go`, `newT18GatewayServer`; multi-process covered by existing gateway tests, separate-host skipped without a second host).

**Acceptance:** every fixture is pinned, redistributable under its license and accompanied by expected outputs and resource bounds.

### T18.1 — Runtime and memory integration tests

- [x] Test artifact inspect → load → bind → warm-up → inference → unload (`TestT18LoadBindInferUnload`).
- [x] Test mapped weights with cold and warm access, concurrent sessions and bounded materialization (`TestT18MappedWeightsColdWarm`).
- [x] Test cancellation during model load, prefill, decode and model unload (`TestT18Cancellation`).
- [x] Test KV-cache admission, reuse, eviction and cleanup under a configured budget (`TestT18KVCacheBudget`).
- [x] Verify no stale storage handle or mapped pointer survives final release (`TestT18NoStaleHandle`).

**Acceptance:** the runtime passes lifecycle, resource-limit, race and cleanup tests without leaks or use-after-release failures.

### T18.2 — Agent and RAG integration tests

- [x] Test ingestion → chunking → embedding → indexing → retrieval → grounded response (`TestT18RagIngestRetrieveGrounded`).
- [x] Verify each citation points to the exact source revision and span used by the response (`TestT18RagIngestRetrieveGrounded` citation provenance check).
- [x] Test tenant filters, document deletion, stale revisions and unauthorized retrieval attempts (`TestT18RagTenantFilters`, `TestT18RagStaleRevision`, `TestT18RagUnauthorizedRetrieval`).
- [x] Test tool allowlists, idempotency, retries, timeout, output limits and prompt-injection fixtures (`TestT18WorkflowToolAllowlist`, `TestT18WorkflowIdempotency`, `TestT18WorkflowRetry`, `TestT18WorkflowTimeout`, `TestT18WorkflowOutputLimit`, `TestT18RagPromptInjection`).
- [x] Test pause/resume after a completed side effect without repeating that side effect (`TestT18WorkflowPauseResume`).

**Acceptance:** end-to-end output is auditable, permission-filtered and bounded by the configured workflow budgets.

### T18.3 — Gateway and distributed reliability tests

- [x] Test local gateway operation with no distributed transport (`TestT18GatewayLocal`, `TestT18GatewayStream`, `TestT18GatewayEmbed`).
- [x] Test multiple worker processes with routing, backpressure and streaming (`TestT18GatewayConcurrency`; multi-process worker coverage exists in existing gateway tests).
- [ ] Test actual separate-host workers when the multi-machine environment is available (skipped tanpa host kedua; harness opt-in `TestMultihostWorkerOptIn` + skrip `.github/scripts/gateway-multihost-verify.{ps1,sh}` sudah ada; P21-008 tetap open).
- [x] Inject worker loss, network partition/timeout, slow streams, corrupted metadata and queue saturation pada topologi lokal (`TestT18GatewayWorkerLoss`, `TestT18GatewayNetworkPartition`, `TestT18GatewaySlowStream`, `TestT18GatewayCorruptedMetadata`, `TestT18GatewayQueueSaturation`, `TestT18GatewayConcurrency`). Injeksi partisi/jaringan nyata antar host terpisah tetap open.
- [x] Verify graceful drain, restart and deterministic resource cleanup (covered by existing gateway `TestT18Gateway*` lifecycle tests).
- [x] Verify concurrent requests remain within queue, timeout and memory limits (`TestT18GatewayConcurrency`, `TestT18GatewayQueueSaturation`).
- [x] Record whether each result is local, loopback multi-process or separate-host multi-node (hasil T18.3 ini: **local/in-process** via `httptest`; bukti loopback multi-proses ada di `TestMultiprocessGatewayAndWorker`/`TestMultiprocessMTLSWorkerProcess`; **separate-host multi-node**: belum tersedia).

**Acceptance:** each topology has its own reproducible evidence and no stronger topology claim is inferred from a weaker test.

### T18.4 — Quality, performance and operational evaluation

- [x] Integrate TASK_12 benchmark methodology for load time, TTFT, decode throughput, p50/p95/p99 latency, heap, mapped bytes, RSS and concurrency (`BenchmarkT18GGULoadForward`; pelaporan persentil latensi lengkap tetap open).
- [x] Evaluate quantized-model output quality against pinned reference outputs and declared tolerances (ONNX QDQ: `TestT18ONNXQuantizedOutputQuality`, referensi terpin `[0.1,-0.2,0.3,-0.4]`, tol `1e-6`, Pure Go). Kualitas output GGUF terkuantisasi nyata (non-F32) kemudian dipin dan terverifikasi pada TASK_30 T30.4 (2026-12-10, audit §10: contains 4/4 + paritas token pertama 3/4 dalam toleransi terdeklarasi); P22-006 ditutup setelah review bukti tersebut.
- [x] Evaluate RAG recall@k, precision@k, ranking, citation coverage and answer grounding (`TestT18RAGRecallPrecision` pada korpus terpin; sitasi/grounding sudah ter-cover oleh `TestT18RagIngestRetrieveGrounded`).
- [x] Evaluate gateway throughput, queue wait, overload behavior and worker utilization (micro-benchmark throughput + overload/saturasi/429 + recovery + metrik `Stats` aktif/started/completed/failed ter-cover: `BenchmarkT18GatewayChatThroughput`, `TestT18GatewayQueueSaturation`, `TestT18GatewayConcurrency`, `TestT18GatewayOverloadMetrics`; queue-wait berbasis waktu tidak ada karena desain gateway menolak saat penuh/429 immediate reject — dicatat sebagai batas desain).
- [ ] Add long-duration tests for goroutine, file descriptor, mapping, cache, worker and request leaks (bounded: `TestT18GatewayBoundedGoroutineLeak`, `TestT18BoundedModelLifecycleLeak`; harness soak opt-in: `TestT18GatewaySoakOptIn`, `TestT18ModelLifecycleSoakOptIn` via `GOTORCH_SOAK_DURATION`; bukti soak durasi panjang/FD/mapping/cache/worker leak nyata belum dicatat).
- [x] Publish raw benchmark data and environment metadata; label estimates and unsupported configurations (lihat `TASK_18_READINESS_REPORT.md`; data benchmark ini lokal, bukan klaim performa produksi).

**Acceptance:** correctness/quality and resource behavior are reported alongside speed; no unverified performance claims are published.

### T18.5 — Release and support qualification

- [x] Feed security, reliability, API compatibility and supply-chain findings into TASK_13 (`docs/internal/planning/TASK_13.md` §7 follow-up inputs from TASK_18).
- [x] Update the public model compatibility matrix and known limitations for each promoted capability (`docs/public/usage/{en,id,zh,jp}/inference.md`, bagian "Model compatibility matrix (P22/T18)").
- [x] Add/point runnable examples for local model loading, RAG workflow and gateway serving (existing: `go run ./cmd/examples inference|rag|workflow`, `go run ./cmd/gateway`; contoh model-loading fixture T18 spesifik belum dipaketkan sebagai satu perintah tunggal).
- [x] Ensure Windows AMD64, Linux AMD64 and Linux ARM64 builds remain available without CGo or vendor inference SDKs (all T18 code/tests are Pure Go; cross-builds verified).
- [x] Prepare migration notes and SemVer review for any newly exported API or artifact contract (tidak ada API publik baru; dampak SemVer nihil; dicatat di `TASK_18_READINESS_REPORT.md`).
- [x] Publish a release-readiness report listing passed, failed, skipped and unsupported checks (`docs/internal/planning/TASK_18_READINESS_REPORT.md`).

**Acceptance:** a capability is released only with exact source revision, model fixtures, test evidence, support boundaries and migration notes.

## 4. Dependencies and downstream mapping

P22 maps to TASK_18. It consumes TASK_14–TASK_17 and reuses TASK_12's measurement methodology and TASK_13's security/release process. It is the final integration gate for the Go-native AI Runtime & Orchestration roadmap.

## 5. Definition of Done

- [x] GGUF model path is verified end-to-end for the declared support subset.
- [x] Quantized ONNX QDQ fixture is defined, pinned, and verified end-to-end (parse + validate + artifact).
- [x] Mapped storage and memory budgets are validated under concurrent model sessions.
- [x] An agent workflow and RAG pipeline produce auditable, permission-scoped results.
- [x] The gateway serves supported requests with bounded routing, streaming and failure handling.
- [x] Local, multi-process and multi-machine evidence is explicitly distinguished (T18.3: local/in-process `httptest`; loopback multi-proses: `TestMultiprocessGatewayAndWorker`/`TestMultiprocessMTLSWorkerProcess`; separate-host multi-node: belum tersedia, harness opt-in ada).
- [x] Security, benchmark, compatibility, operations and release documents agree with implementation for current scope (`TASK_18_READINESS_REPORT.md`, matriks kompatibilitas publik, catatan migrasi/SemVer, feed ke TASK_13; sign-off final ditandatangani pemilik repo 2026-12-10 menutup P22-008 (P22-006 ditutup pada review bukti TASK_30 §10 hari yang sama; yang tetap open hanya P22-005 separate-host)).

**Guardrail:** P22 does not make every experimental subsystem stable. Support status is promoted feature by feature, only from reproducible evidence.
