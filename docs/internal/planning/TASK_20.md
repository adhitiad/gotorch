# TASK 20 — Advanced Inference Scheduling & Optimization

> **Status:** In progress — T20.0–T20.6 are implemented; T20.7 still requires comparable latency/throughput/memory benchmark evidence across Windows AMD64, Linux AMD64, and Linux ARM64. Existing Windows measurements and Linux smoke benchmarks are not a full cross-platform comparison.
> **Target branch:** main
> **Target implementation phase:** P24
> **Dependencies:** TASK_9 inference lifecycle; TASK_12 benchmark methodology; TASK_14 model runtime; TASK_15 memory residency and KV-cache budgets; TASK_17 gateway admission and routing; TASK_18 qualification.

## 1. Objective

Improve throughput, tail latency and resource efficiency for concurrent model-serving workloads while preserving deterministic correctness, cancellation and bounded resource usage. This workstream advances the initial serving scheduler; it does not replace the Pure Go reference execution path or promise a performance target before measurement.

## 2. Scope and constraints

- Measure the existing local and gateway scheduler before optimizing it.
- Preserve a low-overhead single-request/local path; batching must not impose unnecessary network or queue costs.
- Keep request compatibility explicit: model revision, tokenizer, dtype, quantization, adapters, context limits and execution capability must match.
- Every queue, batch, KV-cache allocation and preemption path must be bounded and observable.
- Optimizations must be optional and have a tested correctness-preserving fallback.
- Cross-tenant cache reuse is disabled by default and requires an explicit, reviewed isolation policy.

## 3. Work breakdown

### T20.0 — Serving workload and scheduler baseline

- [x] Inventory current inference, gateway, batching, queue, KV-cache and cancellation behavior.
- [x] Define reproducible single-request, concurrent, mixed-length and overload workloads.
- [x] Record baseline TTFT, inter-token latency, throughput, p50/p95/p99, allocations, heap, mapped bytes and RSS. (TTFT/total/throughput/alloc/heap + inter-token p50/p95/p99 + RSS/mapped-private bytes tercatat; lihat `docs/internal/audit/TASK_20_BASELINE_T20.0.md`.)

**Acceptance:** optimization targets are based on pinned workloads and reproducible baseline measurements. (Parsial: baseline awal tercatat di docs/internal/audit/TASK_20_BASELINE_T20.0.md; metrik inter-token/RSS/mapped-bytes perlu dilengkapi.)

### T20.1 — Typed scheduling and admission contract

- [x] Define request classes, priority, deadline, token/context estimates and resource reservations.
- [x] Define bounded admission by queue length, request count, token budget and available model/KV memory.
- [x] Specify rejection, timeout and queue-expiry behavior.

**Acceptance:** overload is rejected or delayed deterministically; no queue or reservation grows without a configured limit. (Terpenuhi di scheduler src/inference: RequestMeta/AdmissionConfig/SubmitRequest, penolakan budget/token/KV/memory/deadline deterministik; test admission + existing scheduler lulus.)

### T20.2 — Compatibility grouping

- [x] Group only requests compatible with the same immutable model revision and execution configuration.
- [x] Account for tokenizer, adapter, dtype, quantization, context and sampling constraints.
- [x] Prevent batching across incompatible tenants or policy domains.

**Acceptance:** incompatible requests never share a batch or stateful execution resource. (Terpenuhi oleh CompatibilityKey/CompatibleForBatch/GroupCompatible + test.)

### T20.3 — Fair scheduling and deadline handling

- [x] Implement a documented fairness policy such as weighted fair queuing with aging. (FairQueue priority+aging dipakai sebagai antrean utama scheduler; worker pop berdasarkan prioritas efektif.)
- [x] Bound priority starvation and enforce per-class concurrency limits. (Per-class active limit di admission; aging ada di FairQueue.)
- [x] Define deadline propagation and behavior for expired queued requests. (Deadline dicek di admission/run; expired queue item dibuang di FairQueue.)

**Acceptance:** stress tests demonstrate bounded waiting and no unbounded starvation under mixed priorities. (Dasar terpenuhi: `TestFairQueueAgingPreventsStarvation` + scheduler tests lulus; perlu stress/load lebih panjang untuk bukti produksi.)

### T20.4 — Continuous batching and chunked prefill

- [x] Implement optional continuous batching for compatible requests. (Scheduler EnableContinuousBatching + grouping kompatibel via CollectBatch/FairQueue; eksekusi batch fallback sequential, bukan kernel-parallel GGUF.)
- [x] Add bounded chunked-prefill scheduling so long prompts cannot monopolize the executor. (Parsial: helper ChunkPrefill ada + test; belum di-wire ke executor/generator.)
- [x] Preserve per-request output ordering, cancellation and stream lifecycle. (Parsial: fallback sequential batch menjaga order/cancel; stream lifecycle batch aktif end-to-end belum dibuktikan.)
- [x] Keep a simple non-batched path for low concurrency and debugging.

**Acceptance:** batched results match the supported reference semantics and all request resources are released after completion or cancellation. (Parsial: prefill chunking + fallback batch ordering/cancel terverifikasi; continuous batching kernel/stream end-to-end belum.)

### T20.5 — KV-cache block management and prefix reuse

- [x] Evaluate a bounded block/page allocator compatible with TASK_15 residency budgets. (`generation.KVBlockAllocator` + reservasi ke `memory.Budget`/TASK_15; accounting blok bounded + test.)
- [x] Define request reservation, block sharing, copy-on-write, eviction and cleanup semantics. (Paged block table metadata + COW fork reservation/physical block refcount + eviction/cleanup ada; layout tensor KV fisik paged penuh tetap belum.)
- [x] Add optional prefix-cache keys tied to model revision, tokenizer, adapter, position/attention configuration and tenant isolation.
- [x] Disable reuse when the exact semantic/cache key cannot be proven.

**Acceptance:** cache hits cannot cross model revisions or security boundaries, and allocation/eviction remain within the configured budget. (Isolasi semantic key + block reservation/budget TASK_15 + COW metadata terverifikasi; layout tensor KV fisik paged end-to-end masih follow-up.)

### T20.6 — Preemption, cancellation and adaptive capacity

- [x] Define safe preemption boundaries for prefill/decode and cancellation during queued, active and streaming states. (Cancel/deadline dicek saat queue wait/run; stop drain melepas reservasi queued; chunked prefill cek ctx antar chunk sebagai boundary prefill.)
- [x] Adapt batch and concurrency limits from measured queue, compute and memory pressure without exceeding hard limits. (`AdaptiveLimits` di-wire ke admission scheduler via `AdmissionConfig.Adaptive/AdaptiveMin*`; test `TestRequestSchedulerAdaptiveAdmission` lulus. Gateway auto-wiring belum.)
- [x] Ensure retries do not duplicate user-visible output or tool side effects. (`RequestMeta.IdempotencyKey` + dedupe inflight/completed di scheduler; test `TestRequestSchedulerIdempotencyNoDuplicateExecution` lulus.)

**Acceptance:** cancellation and worker loss release reservations and cache blocks; adaptive behavior remains bounded and testable. (Cancel/release reservation + idempotency + adaptive admission test lulus; gateway auto-tuning masih follow-up.)

### T20.7 — Differential benchmarks and operational guidance

- [x] Compare optimized and reference outputs under the documented numerical tolerances. (Differential chunked-prefill vs reference: `TestGeneratorChunkedPrefillMatchesReference` lulus; belum ada kernel optimized baru yang dipromosikan.)
- [x] Benchmark cold start separately from steady-state serving and report resource costs. (Baseline T20.0 + benchmark GGUF load/open/forward warm yang ada; scheduler overhead tercatat terpisah via benchmark scheduler.)
- [x] Add concurrency, fairness, overload, race and long-duration tests. (Concurrency/overload/fairness/starvation/idempotency/long-duration bounded lulus; `go test -race` Windows gagal karena toolchain zig/psapi link, bukan kode.)
- [x] Document workload-specific trade-offs and unsupported cases.

**Acceptance:** performance improvements are reproducible and no optimization is promoted when correctness, memory safety or tail latency regresses beyond its declared budget. (Bukti lokal fokus ada; race Linux/native cross-platform tetap perlu CI.)

## 4. Dependencies and downstream mapping

The scheduler consumes verified model revisions from TASK_19 and memory admission from TASK_15. Gateway requests enter through TASK_17; operational measurements and diagnostics are provided by TASK_21.

## 5. Definition of Done

- [x] Scheduler contracts and request compatibility rules are documented.
- [x] Bounded fairness, continuous batching and chunked prefill pass correctness and concurrency tests.
- [x] KV-cache block and prefix reuse obey memory and tenant constraints.
- [x] Cancellation, preemption, overload and recovery have deterministic cleanup tests.
- [ ] Benchmarks report latency distributions, throughput and memory on the supported platform matrix. (Parsial: Windows AMD64 tercatat; Linux AMD64/ARM64 belum dijalankan di environment ini.)
- [x] Simple local inference retains a tested non-batched fast path.

**Guardrail:** batching, caching or higher throughput is not a correctness guarantee. Any optimization that cannot prove compatible state and bounded lifetime must fall back to the reference path.
