# TASK 8 — Data Engine & Dataset Infrastructure

> **Status:** Planned
> **Target branch:** `main`
> **Related published contracts:** `docs/public/api/DATA_ENGINE.md`, `docs/public/guides/DISTRIBUTED.md`, `KNOWN_LIMITATIONS.md`
> **Dependencies:** TASK_4 tensor/ragged semantics; TASK_6 tokenizer and modality schemas; TASK_7 training consumption patterns.

## 1. Objective

Make the data engine capable of feeding large-scale training and inference workflows with predictable memory, bounded parallelism, deterministic sampling, streaming, sharding, and multimodal support.

The current main branch already documents Dataset, Sample, Sampler, Batch, Batcher, transforms, prefetch/DataLoader contracts, and JSONL/NDJSON and CSV streaming adapters. These are foundations, not a complete remote dataset platform or a universal data pipeline.

## 2. Principles

- Dataset values and external files are untrusted input.
- Every loader/queue/cache has explicit memory and concurrency limits.
- Dataset transformations are deterministic when configured as deterministic.
- A dataset adapter does not automatically imply a training-compatible tensor batch.
- Data pipeline contracts must not pull Python runtime into the GoTorch core.
- Remote access, credentials, and cloud storage are optional adapters.

## 3. Work breakdown

### T8.0 — Data engine audit

- [ ] Audit `src/data`, sampler, batcher, collate, transforms, streaming sources, tokenizer adapters, checkpoint integration, and tests.
- [ ] Inventory implemented formats: in-memory, JSONL/NDJSON, CSV, and other adapters only when code/tests confirm them.
- [ ] Record loader throughput, queue depth, memory, allocations, and cancellation behavior.
- [ ] Map sample field schemas to model/tokenizer/tensor use cases.

**Acceptance:** current implemented contracts and limitations are accurate and measurable.

### T8.1 — Dataset abstraction and composition

- [ ] Define finite random-access, streaming/iterable, map-style, and shard-aware dataset contracts as distinct interfaces.
- [ ] Add dataset composition: concat, subset, filter, map, interleave, and bounded repeat.
- [ ] Define length-known versus unknown-length sources.
- [ ] Define deterministic dataset identity/version metadata.
- [ ] Make close, cancellation, and concurrent access behavior explicit.
- [ ] Avoid implicit materialization of an entire remote/streaming dataset.

**Acceptance:** dataset composition preserves order/identity where promised and supports bounded lazy execution.

### T8.2 — DataLoader and prefetch robustness

- [ ] Audit bounded worker/queue implementation and cancellation on early consumer exit.
- [ ] Add backpressure and clear shutdown semantics.
- [ ] Add worker panic isolation only where it can be recovered safely and diagnosed.
- [ ] Support pinned/prefetch transfer only when a real backend capability exists.
- [ ] Add deterministic ordering modes and an explicit unordered mode if useful.
- [ ] Add memory-budget enforcement for samples and batches.
- [ ] Test slow/failed source, cancellation during read, early iterator close, and concurrent iterators.

**Acceptance:** no goroutine/channel leak; workers and queues are bounded; results obey the selected ordering policy.

### T8.3 — Streaming formats and storage adapters

- [ ] Harden JSONL/NDJSON and CSV against oversized records, malformed fields, invalid encodings, and cancellation.
- [ ] Evaluate Parquet, Arrow, record batches, and memory-mapped sources through optional Go adapters.
- [ ] Define schema registry and versioning for dataset fields.
- [ ] Add compression support with resource and expansion limits.
- [ ] Support local files and pluggable remote blob/object storage without mandatory cloud dependencies.
- [ ] Add resumable/seekable streaming only when source supports stable offsets/ranges.

**Acceptance:** every format has bounded reader/writer tests, malformed-input coverage, and explicit dependency/license review.

### T8.4 — Collation, padding, and variable-length batches

- [ ] Define tensor-aware collate contracts for numeric, text, image, audio, and multimodal samples.
- [ ] Add padding/truncation and masks with explicit left/right policy.
- [ ] Integrate TASK_4 ragged/nested representations where avoiding padding is beneficial.
- [ ] Add sequence packing/bucketing and length-aware batching.
- [ ] Preserve sample IDs and original positions through transforms and distributed sharding.
- [ ] Test mixed lengths, empty sequences, zero-sized inputs, and invalid schema.

**Acceptance:** collated batches preserve sample identity and produce tensors that satisfy TASK_4/TASK_6 shape contracts.

### T8.5 — Sampling and distributed sharding

- [ ] Extend deterministic sampler seed/epoch state and checkpoint restore.
- [ ] Implement weighted sampling, replacement/no-replacement, bucket sampling, and distributed partitioning as needed.
- [ ] Define exactly-once/at-least-once semantics for streaming sources.
- [ ] Make rank/world-size and shard epoch explicit.
- [ ] Handle uneven shards, final partial batches, and changed world size.
- [ ] Add cross-process deterministic shard fixtures.

**Acceptance:** a resumed epoch reproduces the same sample order and distributed shards are disjoint/complete according to the declared strategy.

### T8.6 — Transform pipeline and caching

- [ ] Define transform schema, deterministic/random behavior, and versioning.
- [ ] Add bounded transform concurrency and cancellation.
- [ ] Add memory/disk cache abstraction with size limits, TTL/invalidation, and integrity metadata.
- [ ] Cache only data whose identity and transform versions are stable.
- [ ] Add content fingerprints without leaking sensitive dataset values.
- [ ] Support preprocessed feature caches for expensive multimodal transforms.

**Acceptance:** cache cannot serve stale or incompatible results; resource limits and invalidation are tested.

### T8.7 — Tokenizer and modality integration

- [ ] Integrate tokenizer outputs with stable text, token IDs, attention masks, and sequence lengths.
- [ ] Add image decode/resize/crop/normalize adapters.
- [ ] Add audio decode/resample/segment/feature adapters.
- [ ] Add video frame sampling and timestamp metadata with decode limits.
- [ ] Support multimodal pairing and alignment metadata.
- [ ] Keep tokenizer/model support tied to TASK_6 compatibility manifest.
- [ ] Add fixture datasets small enough for regular CI.

**Acceptance:** each modality has bounded, deterministic preprocessing fixtures and end-to-end batch examples.

### T8.8 — Dataset registry, manifests, and security

- [ ] Define versioned dataset manifests with source, split, schema, encoding, shard layout, checksums, and licensing metadata.
- [ ] Add local dataset catalog and optional Hub/object-store adapters.
- [ ] Define artifact provenance and trust policy separately from checksums.
- [ ] Validate paths to prevent traversal and unsafe extraction.
- [ ] Enforce limits for compressed/uncompressed bytes, dimensions, number of records, and nested payloads.
- [ ] Record data privacy and retention considerations for logs/cache.

**Acceptance:** datasets can be identified, validated, and reused reproducibly; unsafe or unbounded inputs are rejected.

### T8.9 — Performance and documentation

- [ ] Benchmark records/sec, samples/sec, tokens/sec, wait time, transforms/sec, allocations, cache hit rate, and peak memory.
- [ ] Profile worker scaling and queue depth.
- [ ] Add stress tests for large records, slow storage, cancellation, and concurrent consumers.
- [ ] Update DATA_ENGINE API docs and examples with only tested adapters.

**Acceptance:** data pipeline bottlenecks can be separated from model compute and all limits are documented.

## 4. Dependencies and downstream mapping

TASK_8 depends on TASK_4 tensor/ragged contracts and TASK_6 tokenizer/modality semantics. It enables TASK_7 training, TASK_9 online/offline inference, TASK_10 model/data ecosystem, and TASK_12 representative performance tests.

## 5. Definition of Done

- [ ] Map-style and streaming dataset paths have stable contracts.
- [ ] Loaders provide bounded concurrency, memory, and backpressure.
- [ ] Distributed sampling/sharding is deterministic and resumable.
- [ ] Every external format has bounded parser tests.
- [ ] Multimodal collation works for declared modalities.
- [ ] Benchmarks and examples execute in CI.

## 6. Progress

| Area                | Main baseline                | Required gap closure                       |
| ------------------- | ---------------------------- | ------------------------------------------ |
| Dataset/Sample      | Implemented contract slice   | Composition, identity, streaming semantics |
| Samplers/Batcher    | Implemented                  | Epoch state and broader sampling           |
| DataLoader/prefetch | Implemented bounded contract | Backpressure/early close/stress proof      |
| JSONL/CSV           | Streaming adapters           | Hardening and schema/format expansion      |
| Distributed data    | Partial                      | Deterministic sharding/resume              |
| Multimodal data     | Limited                      | Tokenizer/image/audio/video pipelines      |
| Cache/registry      | Partial or absent by feature | Bounded reproducible artifacts             |

**Guardrail:** a parser or a DataLoader interface is not evidence of a scalable, multimodal training-data platform.
