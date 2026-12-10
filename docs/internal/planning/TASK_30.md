# TASK 30 — Incremental LLM Inference & Real Checkpoint Qualification

> **Status:** Complete — T30.0–T30.6 implemented and verified 2026-12-10 (`docs/internal/audit/TASK_30_AUDIT_T30.0.md` §7–§15 addenda). T30.4 full multi-prompt qualification pass completed in packed mode (52.55s): quality contains 4/4, first-token parity vs pinned Ollama reference 3/4 within declared tolerance, legacy==block outputs identical. P22-006 closed after evidence review (TASK.md updated 84/89); P24-008 remains open (single-host evidence only).
> **Priority:** P1
> **Target branch:** `main`
> **Related:** [TASK.md](TASK.md) §3.2 · [TASK_14.md](TASK_14.md) · [TASK_18.md](TASK_18.md) · [TASK_20.md](TASK_20.md) · [TASK_22.md](TASK_22.md)

## 1. Problem statement

GoTorch already contains bounded GGUF/ONNX loading and inference functionality, generation paths, and inference-scheduling components such as KV block allocation and cache metadata. These pieces must not be conflated with a fully integrated incremental/paged transformer inference engine.

TASK_25 records the real quantized GGUF checkpoint-quality gate P22-006 as open. TASK_20 also records an open comparable benchmark gate P24-008; this task may produce model/runtime measurements but does not close the broader cross-platform benchmark gate by itself.

## 2. Goals

- Establish the exact supported model architecture, tensor, quantization, and checkpoint matrix.
- Implement and verify incremental token generation where the current path recomputes prior work.
- Integrate actual KV tensor storage with cache/block lifecycle and memory budgets.
- Connect batching and chunked prefill to real model execution rather than scheduler-only metadata.
- Qualify real quantized GGUF checkpoints for correctness and output quality.

## 3. Checklist

### T30.0 — Model and inference capability audit

- [x] Inventory GGUF and ONNX readers, tensor mappings, tokenizer support, model assembly, and generation APIs. (Evidence: `docs/internal/audit/TASK_30_AUDIT_T30.0.md` §1.)
- [x] List supported model architectures and operators with source/test evidence. (Evidence: audit §2 — GGUF `llama`/`mistral`/`qwen2`, decodable GGML F32/F16/Q4_0/Q4_1/Q5_0/Q5_1/Q8_0/Q8_1, closed ONNX registry subset.)
- [x] Distinguish parser/dequantizer coverage from end-to-end checkpoint execution. (Evidence: audit §3 — transformer had no KV state; both production `ForwardFn`s were full-recompute; GPTQ/AWQ/EXL2 remain component-only.)
- [x] Inventory KV block allocator, cache metadata, prefix cache, scheduler, batching, and chunked-prefill components. (Evidence: audit §4 — `KVCache` storage exists but had no production writer; block allocator/paged table are metadata-only; scheduler execution is sequential.)
- [x] Record known unsupported formats, tensor types, model families, and runtime behaviors. (Evidence: audit §5.)

### T30.1 — Incremental generation

- [x] Define the model-facing prefill and decode contract. (Evidence: audit §6; `transformer.KVState`/`DecoderOnlyModel.ForwardWithKV` in `src/transformer/kv_state.go`/`model_kv.go` — transactional state, absolute RoPE/learned offsets, no padding mask or evict-oldest, explicit full-recompute fallback for non-incremental `LoadedModel`s.)
- [x] Implement decode steps that consume only the new token and required cached state. (Evidence: `ForwardWithKV` plumbing through `MultiHeadAttention`/`CausalDecoderBlock` with per-layer K/V concat of only the new projection; `GGUFGenerator` and bundle `bundleForward` run incremental streams and mirror state into `generation.KVCache` via `src/inference/gguf_kv.go`; `generation.Generator.NumCacheLayers` sizes the mirrored cache.)
- [x] Verify generated logits/tokens against the existing reference path on deterministic fixtures. (Evidence: `TestKVForwardPrefillThenDecodeMatchesFullForward`, `TestKVForwardTokenByTokenMatchesFullForward`, `TestKVForwardChunkedPrefillMatchesFullForward`, `TestKVForwardLearnedPositionMatchesFullForward` (tol 1e-5, RoPE/GQA + learned); `TestGGUFIncrementalMatchesFullRecomputeGreedy`, `TestGGUFIncrementalManualForwardMatchesFullHistory`.)
- [x] Cover EOS, maximum-token limits, sampling state, cancellation, and errors. (Evidence: `TestGGUFIncrementalEOSStopAndCancellation` (stop token halts at 1 token; context cancel between steps), `TestGGUFIncrementalContextLimitMidStreamTransactional` (over-limit step rejected with `ErrResourceExhausted`, state unchanged), `TestKVForwardValidationAndTransActionalState` (closed/nil/mismatched state, step beyond MaxSeqLen leaves state untouched); max-token/sampling behavior is covered by the existing `generation.Generator` tests unchanged.)
- [x] Prove that cache state is not reused across incompatible model revisions or requests. (Evidence: `TestKVStateRejectsForeignModel` (layer/head/dtype validation), `TestGGUFIncrementalPrefixSeedReconstruction` (seeded cache reconstructs only for matching prefix/geometry), `TestGGUFIncrementalSeededCacheRejectedForFallbackModel`, `TestGGUFIncrementalStreamIsolationAndConcurrency` (concurrent streams on one generator match sequential results; race-verified with `CC=gcc`).)

### T30.2 — KV tensor and block lifecycle integration

- [x] Connect key/value tensor blocks to the existing allocator and cache metadata. (Evidence: block-mode `KVCache` leases actual tensors from `KVBlockAllocator` (`src/generation/kv_block_tensor.go`, `kv_cache_blocks.go`, `kv_cache_block_ops.go`); `generation.Generator.BlockAllocator` builds per-stream block caches; GGUF/bundle mirror writes deltas via `Append` instead of full `TrySet` (`src/inference/gguf_kv.go`). No paged-attention kernel is claimed — attention still materializes contiguous K/V from transformer state.)
- [x] Define block ownership, refcounts/leases, eviction, reuse, and close semantics. (Evidence: `TensorBlock.Retain/Release` refcounts; pool reuse only with bounded `MaxBlocks`, exact dtype/dims match, full overwrite before read; tail rewrite is copy-on-write per block so shared prefix snapshots are never mutated; `KVCache` block-mode `TrySet`/`Append`/`EvictOldest`/`Reset`/`Close` and `KVBlockAllocator.Close` semantics in code docs + `TestTensorBlockRetainSharing`, `TestKVBlockAllocatorClose`, `TestBlockKVCachePrefixCloneSharingTailCOW`, `TestBlockKVCacheEvictOldest`.)
- [x] Enforce memory budgets before allocating or retaining cache blocks. (Evidence: `AcquireTensorBlock` reserves from the allocator memory budget before `tensor.NewTensor` and rejects partial grants; block-mode `Append`/`TrySet` check logical capacity and acquire all blocks before committing (`TestTensorBlockMaxBlocksAndBudgetBeforeAlloc`, `TestBlockKVCacheBudgetExhaustionTransactional`).)
- [x] Test cache correctness across repeated decode, request cancellation, and concurrent requests. (Evidence: `TestBlockKVCacheAppendAndGetMatchesConcat`, `TestBlockKVCacheCloseAndCancelReleaseLeases`, `TestBlockKVCacheConcurrentCachesSharedAllocator`, `TestTensorBlockConcurrentAcquireRelease`; inference: `TestGGUFBlockMirrorMatchesLegacy`, `TestGGUFBlockCancellationReleasesLeases`.)
- [x] Test prefix-cache reuse only when token prefix, model revision, adapter, and relevant inference settings match. (Evidence: `generation.PrefixCacheKey` proven-key matching already enforced in `generation.Generator`; wired through `GGUFGeneratorOptions`/`TextGenerator` in T30.2 and proven with a counting model in `TestGGUFBlockPrefixKeyMatchAndMismatch` — matching revision+adapter reuses (suffix-only prefill), mismatched revision or adapter never reuses; block-mode clones share leases (`TestBlockKVCachePrefixCloneSharingTailCOW`).)
- [x] Ensure a failed request cannot leak or corrupt another request's cache. (Evidence: transactional acquire-then-commit in block `Append`/`TrySet`/`EvictOldest` (`TestBlockKVCacheTrySetTransactionalFailure`, `TestBlockKVCacheBudgetExhaustionTransactional`); inference isolation `TestGGUFBlockBudgetExhaustionIsolation` — tiny-budget request fails with no leaked leases and a healthy request on the same model still succeeds.)

### T30.3 — Batching and prefill integration

- [x] Connect continuous-batching admission and scheduling to real model execution. (Evidence: `GGUFGenerator.InferFunc()`/`TextGenerator.InferFunc()` adapters (`src/inference/scheduler_infer.go`) plug generation into `RequestScheduler` admission/fairness/grouping/quota; worker batch execution is sequential by default with opt-in `ContinuousBatchConfig.ExecuteConcurrent` running compatible batch members as independent concurrent streams (`TestSchedulerAdapterGGUFEndToEnd`, `TestSchedulerBatchExecutionSequentialVsConcurrent`, `TestSchedulerBatchIncompatibleNeverBatched`). No padded/parallel kernel batch is claimed.)
- [x] Connect chunked prefill to the actual prefill/decode path. (Evidence: `GGUFGeneratorOptions.PrefillChunkSize` and `TextGenerator.PrefillChunkSize` wired to `generation.Generator.PrefillChunkSize` with validation; scheduler `ChunkPrefillTokens` now enforced as an additional batch-token cap in grouping. Parity: `TestGGUFChunkedPrefillMatchesUnchunked` (chunks 1/2/3/100 + block mode), `TestTextChunkedPrefillMatchesUnchunked`.)
- [x] Verify sequence padding/masking, request isolation, fairness, and bounded queue behavior. (Evidence: padding/masking verified at model level for the full-forward reference path (`TestDecoderOnlyPaddingMaskMatchesSingleSequences`); serving streams are batch-1 and never share state — isolation under concurrent batches proven by adapter/grouping tests above plus T30.1/T30.2 stream tests; fairness by existing `FairQueue` priority/deadline/aging tests; bounded queue by existing admission tests (`TestRequestSchedulerQueueFullDeterministic`, `TestRequestSchedulerAdmissionBudget`).)
- [x] Measure whether any sequential fallback remains and document it explicitly. (Evidence: `BenchmarkScheduledBatchGGUF` on this host (Windows AMD64, Ryzen 5 5600G, go1.27.4): 16-request batches took 102.7ms sequential vs 34.7ms concurrent (~3x, goroutine-level only); `BenchmarkChunkedPrefillGGUF`: chunk8 11.4ms vs unchunked 8.3ms per request (single-stream overhead, documented in audit §8). Remaining sequential fallbacks documented: default scheduler batch execution, `TextGenerator` internal serialization, and the absence of a padded batched kernel.)
- [x] Test streaming output, backpressure, cancellation, and client disconnect. (Evidence: `TestGGUFStreamEmitAbortReleasesBlockLeases` (synchronous emit failure aborts generation and releases block leases), `TestSchedulerAdapterCancellationIsolation` (cancelled request does not affect sibling), T30.1 `TestGGUFIncrementalEOSStopAndCancellation`, plus existing generator streaming tests.)

### T30.4 — Real checkpoint and quantization qualification

- [x] Select redistributable, checksum-pinned real GGUF fixtures with documented provenance/license. (Evidence: Qwen/Qwen2.5-0.5B-Instruct-GGUF @9217f5db79a29953eb74d5343926648285ec7e67, Apache-2.0, file qwen2.5-0.5b-instruct-q4_0.gguf 428730208 bytes SHA256 7671c0c304e6ce5a7fc577bcb12aba01e2c155cc2efd29b2213c95b18edaf6ed pinned in `gguf_qual_test.go`; binary not vendored in repo, env-gated path.)
- [x] Test model load, tokenizer, tensor mapping, prefill, incremental decode, and close end-to-end. (Evidence: `TestGGUFRealCheckpointStageTiming` on the pinned file — parse 2.55s, load/bind 105.7s, tokenize+prefill+1 decode 63.0s with correct first token id 12095, close 19.9s; loader fixes for arch-prefixed metadata, reversed GGUF dims, Qwen2 biases, intermediate and RMS epsilon covered by `TestGGUFLoaderQwen2StyleFile`.)
- [x] Compare logits or deterministic token outputs with a pinned reference runtime using declared tolerances. (Evidence: full packed-mode run of `TestGGUFRealCheckpointQualification` PASS (52.55s) against pinned Ollama 0.40.15/llama.cpp goldens under declared tolerance first-token agreement ≥3/4 prompts — measured 3/4 (Paris/oxygen/space match; president prompt diverges at token 1: ` a` vs ` George`), with dense-vs-packed token identity spot-checked on the real file (prompt 1 tokens [12095 11 323] in both modes; divergence from llama.cpp at token 2 is cross-runtime numeric drift, not packed-specific). Outputs and per-prompt agreement recorded in audit §10.)
- [x] Measure output-quality behavior on a defined evaluation set; do not use a successful parser test as a quality result. (Evidence: same run — all 4 defined prompts pass quality contains checks in both legacy and block passes with identical outputs (Paris/oxygen/4/Washington continuations recorded verbatim in audit §10); parser-only success was not counted as quality.)
- [x] Record quantization formats and tensor types actually executed. (Evidence: 291 tensors — Q4_0×169, F32×121 (norms + q/k/v biases), Q8_0×1 (LM head) — from parser inspection logged in audit §10; executed via loader at F32 compute.)
- [x] Keep GPTQ/AWQ/EXL2 and other formats out of the supported matrix until complete checkpoint execution is verified. (Evidence: compatibility manifest `Unsupported` list and public docs unchanged for these formats; no new support claimed in T30.4.)

### T30.5 — Runtime reliability and performance

- [x] Measure prefill latency, decode tokens/second, time-to-first-token, inter-token latency, memory/VRAM where applicable, and cache hit/eviction behavior. (Evidence: `TestT30RuntimePerfEvidence` (opt-in `GOTORCH_T30_PERF=1`) on the bench GGUF fixture — prefill avg 5.6–7.9ms, decode avg 1.7–2.1ms/token (~440–470 tok/s fixture-scale), TTFT p50 ≈5ms, total mean 34–38ms/16 tokens, RSS delta ≈+53MB process-wide, prefix hit/eviction and block lease stats logged; recorded with host/command in audit §9. VRAM: not applicable (CPU-only path). Real-checkpoint load measured separately: parse 2.32s, eager load/bind 139.5s for Qwen2.5-0.5B Q4_0 — see §9.)
- [x] Separate model loading, prefill, decode, queue wait, and serialization time. (Evidence: stopwatch phases parse/load + tracer stage aggregates (load/prefill/decode) + scheduler queue-wait mean/max (126ms/219ms single-worker) + JSON serialization 5.04µs/op measured separately in `TestT30RuntimePerfEvidence`; existing `BenchmarkT20GenerateInterTokenLatency` inter-token percentiles corroborate.)
- [x] Test malformed checkpoints, oversized tensors, invalid offsets, and memory-budget exhaustion. (Evidence: `TestT30MalformedCheckpointsRejected` (truncated, bad magic, oversized dims, tensor size beyond file, empty) + `TestT30LoaderBudgetExhaustion` (tiny mapped budget fails load with `ErrMemoryLimit`, zero residual reservations) in `src/inference/t30_reliability_test.go`, on top of existing interop parser limit/fuzz suites.)
- [x] Test repeated create/run/cancel/close lifecycle and concurrent requests. (Evidence: `TestT30RepeatedLifecycle` (12 load/generate/cancel/close cycles, goroutine delta bounded, allocator leases return to 0 each cycle), `TestT30ConcurrentLifecycle` (4 concurrent load/generate/close), both race-verified with `CC=gcc`; plus T30.1–T30.3 concurrent-stream/scheduler tests.)
- [x] Publish exact hardware, OS, Go version, model revision, quantization, and command. (Evidence: audit §9 records Windows AMD64, Ryzen 5 5600G, go1.27.4, fixture + real Qwen2.5-0.5B-Instruct Q4_0 (HF commit 9217f5d…, SHA256 pinned in `gguf_qual_test.go`), and exact test/benchmark commands; single-host evidence only — P24-008 stays open.)

### T30.6 — Documentation and open-gate reconciliation

- [x] Update model interoperability, inference, quantization, and known-limitations documents. (Evidence: `MODEL_INTEROP.md`, `KNOWN_LIMITATIONS.md`, `MIGRATION.md`, `CORE_CONTRACTS.md`, `NEURAL_NETWORKS.md`, `SCHEDULER_OPERATIONS.md` updated across T30.1–T30.6 to match tested reality, including real-checkpoint qualification status and eager-load cost; audit §10.)
- [x] Close P22-006 only after real quantized GGUF quality evidence is reviewed. (Evidence reviewed 2026-12-10 on completion of the full qualification run above plus P22/T30.5 metric records; P22-006 checked in TASK.md (84/89, five gates remain) with evidence pointer — closure recorded here and in audit §10.)
- [x] Keep P24-008 open until its full comparable cross-platform benchmark criteria are met. (Disposition: all T30.5 measurements are single-host Windows AMD64; P24-008 remains OPEN, not closed by implication.)
- [x] Run inference, interop, runtime, security/fuzz, and relevant CI tests. (Evidence: `go test ./...` pass; interop+runtime subsets pass; `FuzzGGUFParse` 20s PASS (1,017,283 execs); race subsets with `CC=gcc` pass; `go vet ./...`, cross-builds linux/amd64+arm64, and `validate-docs.ps1` pass — commands/results recorded in audit §10.)

## 4. Non-goals

- Claiming all GGUF or ONNX architectures are supported.
- Claiming GPTQ/AWQ/EXL2 end-to-end execution from isolated quantization primitives.
- Treating KV allocator metadata as proof of paged KV tensor execution.
- Treating scheduler-only continuous batching as batched model execution.
- Claiming a benchmark on one host closes cross-platform benchmark qualification.

## 5. Exit criteria

- Incremental prefill/decode works for a documented model subset.
- Actual KV tensors are connected to bounded block allocation and lifecycle.
- Batching/chunked prefill behavior is verified against real execution or explicitly marked unsupported.
- At least one real, checksum-pinned quantized GGUF checkpoint passes end-to-end correctness and quality qualification.
- P22-006 evidence is recorded; P24-008 is not closed by implication.
- Public model/quantization claims match tested reality.

## 6. Evidence record

Record checkpoint URL/license/revision/hash, architecture, tokenizer, quantization/tensor types, reference runtime, parity tolerance, evaluation set, hardware, commands, latency/memory metrics, and CI runs.

This planning document does not assert that paged KV execution or new quantization support already exists.
