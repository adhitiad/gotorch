# TASK 8 — Data Engine & Dataset Infrastructure

> **Status:** In progress — T8.0 data engine audit, T8.2 DataLoader/prefetch robustness, T8.3 streaming formats & storage adapters, and T8.6 transform pipeline & caching complete (2026-12-06)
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

- [x] Audit `src/data`, sampler, batcher, collate, transforms, streaming sources, tokenizer adapters, checkpoint integration, and tests. Evidence: [`TASK_8_AUDIT_T8.0.md`](TASK_8_AUDIT_T8.0.md) — whole-package code/test audit with evidence levels E0–E3 (§1, §5 gaps G1–G16); package is race-clean under the full local `go test -race ./...` run (2026-12-06).
- [x] Inventory implemented formats: in-memory, JSONL/NDJSON, CSV, and other adapters only when code/tests confirm them. Evidence: audit §1.5 — implemented: in-memory `boundedDataset` (via `NewSourceDataset`), `SliceSource`, `JSONLSource` (1 MiB line / 4096-field limits), `CSVSource` (4096-column / 1 MiB-field limits); absent (E0): Parquet, Arrow, mmap, compression, remote/object storage.
- [x] Record loader throughput, queue depth, memory, allocations, and cancellation behavior. Evidence: audit §2 medians on this host (DataLoader throughput 41.1 µs/op, 0.78 MB/s fixture, 69 allocs/op; batcher pipeline 24.6 µs/op; sampler index 0 allocs) with method caveats; queue depth is configuration-derived (`workers ≤ 64`, `prefetch ≤ 1024`, in-flight ≤ workers+prefetch); cancellation behavior summarized in audit §3 (per-component checkpoints; blocked source reads are not interruptible mid-read, gap G5).
- [x] Map sample field schemas to model/tokenizer/tensor use cases. Evidence: audit §4 — `x`/`y` → MLP recipe, `input_ids`/`target_ids` → SFT/TransformerRecipe via `CollectSFTSamples`, instruction/input/output → `InstructionCollate`, prompt/chosen/rejected → `DPOCollate` → `CollectDPOSamples` → DPO, generic fields → formatter/normalizer; PPO reward samples have no data-layer schema (gap G16).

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

- [x] Audit bounded worker/queue implementation and cancellation on early consumer exit. Evidence: T8.0 audit §1.3/§3 (`loader.go`: workers ≤64, prefetch ≤1024, jobs/results/ordered channel capacities, in-flight ≤ workers+prefetch, dispatcher reorder window); early-exit behavior pinned by `TestDataLoaderCancellation`, `TestPipelineCancelDuringRead`, `TestDataLoaderWorkerFailure`, and new `TestDataLoaderSlowSourceCancellation`.
- [x] Add backpressure and clear shutdown semantics. Evidence: backpressure was already structural (bounded channels + dispatcher in-flight window) and is now documented as the mechanism in `DATA_ENGINE.md`; shutdown semantics made explicit — `Close` is idempotent and remains the synchronization point that waits for workers, `Next` after `Close` returns `ErrInvalidState` (stored pipeline error takes precedence), and a defect was found and fixed en route: `Next`'s cancellation branches called `cleanup()` and blocked until in-flight reads finished, so `Next` now returns promptly on cancellation while `Close` keeps the wait. Tests: `TestDataLoaderEarlyCloseSemantics`, `TestDataLoaderSlowSourceCancellation`.
- [x] Add worker panic isolation only where it can be recovered safely and diagnosed. Evidence: `BatchIterator.buildBatch` recovers panics from dataset/sampler/collate, converts them to a pipeline error wrapping `errs.ErrInvalidState` with the panic value preserved, and fails the pipeline via the normal first-error path; recovery is safe because workers are stateless per job. Test: `TestDataLoaderWorkerPanicIsolated` (process survives, error carries the panic value).
- [x] Support pinned/prefetch transfer only when a real backend capability exists. Evidence: no pinned-memory capability exists anywhere in `src/` (tree search for pinned/pin APIs returns nothing; tensors are host-memory), so no pinned API was added; `loader.go` and `DATA_ENGINE.md` now state explicitly that prefetch is goroutines/channels over host memory and a pinned path must not be added until a backend capability exists.
- [x] Add deterministic ordering modes and an explicit unordered mode if useful. Evidence: `OrderingMode` with `OrderingDeterministic` (default, dispatcher reorders by batch index) and `OrderingUnordered` (completion order), selectable via `LoaderOptions`/`NewDataLoaderWithOptions` (additive API; `NewDataLoader` unchanged). Test: `TestDataLoaderUnorderedMode` — with batch 0 delayed 300 ms, deterministic mode still yields batch 0 first while unordered yields a later batch first and the full set remains complete.
- [x] Add memory-budget enforcement for samples and batches. Evidence: `LoaderOptions.MaxBatchBytes` + caller-provided `EstimateSampleBytes`, enforced per produced batch in the worker (accumulation stops at first excess, negative estimates rejected, estimator errors propagated); off by default for compatibility, complementing the pre-existing in-flight count bound. Tests: `TestDataLoaderBatchMemoryBudget` (exceeded / exactly-at-limit / estimator-error / negative-estimate subtests) and `TestDataLoaderOptionsValidation`.
- [x] Test slow/failed source, cancellation during read, early iterator close, and concurrent iterators. Evidence: new `src/data/loader_robustness_test.go` (ctx-ignoring slow source with prompt `Next` cancellation and bounded `Close`, clean early close + idempotent `Close` + post-close `Next`, two interleaved iterators over one loader) on top of the pre-existing failure/cancellation/resource-bounds suites; full package passes under `-race` together with `src/training`.

**Acceptance:** no goroutine/channel leak; workers and queues are bounded; results obey the selected ordering policy.

### T8.3 — Streaming formats and storage adapters

- [x] Harden JSONL/NDJSON and CSV against oversized records, malformed fields, invalid encodings, and cancellation. Evidence: JSONL now enforces 1 MiB line / 4096-field / 256 KiB key-and-string / depth-32 / 16,384-node limits with recursive UTF-8 validation and per-line context rechecks (refactored onto `bufio.Reader`); CSV enforces 4096 columns / 1 MiB per field / 4 MiB per record with UTF-8 validation of header and fields. Tests: `TestJSONLSourceHardening`, `TestCSVSourceHardening` (oversized line, deep nesting, node flood, invalid UTF-8, oversized nested string/record), plus pre-existing source fuzz seeds. Residual declared: a read already blocked in the underlying reader cannot be interrupted mid-read (documented in `DATA_ENGINE.md`).
- [x] Evaluate Parquet, Arrow, record batches, and memory-mapped sources through optional Go adapters. Evidence: evaluation outcome recorded in `DATA_ENGINE.md` format status table — Parquet/Arrow **not adopted** because the supply-chain policy (`verify-supply-chain.ps1`) allows only `purego` and `golang.org/x/sys`, so adoption requires a dependency and license review first; memory-mapped sources **deferred** (no stdlib cross-platform mmap within the allowed dependencies, and seekable file streaming covers the resume need); record batches are already represented in-memory by `Batch`. No new dependencies were added.
- [x] Define schema registry and versioning for dataset fields. Evidence: new `src/data/registry.go` — `FieldKind` (any/string/int64/float64/bool and slice kinds), `FieldSpec`, versioned `Schema` with presence+kind `Validate`, and a concurrent-safe `SchemaRegistry` (`Register` with shape validation and duplicate rejection, `Get`, `Latest`, sorted `Names`, defensive copies); `DefaultSchemaRegistry()` registers instruction/preference v1 matching the existing schemas. Tests: `TestSchemaRegistry*` including concurrent access (race-clean).
- [x] Add compression support with resource and expansion limits. Evidence: `NewCompressedReader` (`compression.go`) supports gzip (stdlib) and none, caps total decompressed bytes (default 1 GiB, configurable, negative rejected), and closes the gzip+underlying chain; unknown formats and corrupt gzip headers are rejected at construction. Writers added for round-trip symmetry: `WriteJSONL` (line-limit enforced) and `WriteCSV` (header/field validation). Tests: `TestCompressedReaderGzipJSONL`, `TestCompressedReaderExpansionLimit`, `TestCompressedReaderValidation`, `TestSourceWritersRoundTrip`.
- [x] Support local files and pluggable remote blob/object storage without mandatory cloud dependencies. Evidence: `ObjectStore` interface (`Open(ctx,key)`) with shipped `LocalObjectStore` (existing-directory root; relative slash keys only — absolute/volume/backslash/NUL/`..`-escaping keys and directories rejected, containment rechecked after join) plus `NewJSONLSourceFromObject`/`NewCSVSourceFromObject`; any remote backend implements the same interface downstream with no cloud SDK in core. Tests: `TestJSONLSourceFromObject`, `TestCSVSourceFromObject`, `TestLocalObjectStore` (traversal battery, nested keys, missing objects, cancelled context).
- [x] Add resumable/seekable streaming only when source supports stable offsets/ranges. Evidence: `SeekableSource` interface; file-backed `JSONLSource` implements exact byte-offset `Seek`/`ByteOffset` (offset counts every consumed line including skipped empties; line numbers restart at the seek point) enabling read-N → record offset → reopen → seek → resume; reader-based sources return `ErrUnsupportedOperation`; `CSVSource` deliberately does not implement it (buffered `csv.Reader` offsets are unstable and resume would need header reparse), documented in code and `DATA_ENGINE.md`. Test: `TestJSONLSourceSeekResume`.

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

- [x] Define transform schema, deterministic/random behavior, and versioning. Evidence: `TransformDescriptor{Name, Version, Deterministic}` + `DescribedTransform` interface, `WithDescriptor`/`DescriptorOf` helpers, `TransformChain` descriptor aggregation (composite name, max version, deterministic = AND of members, undescribed member ⇒ undescribed chain), and a built-in descriptor for `RequireFields` (`require-fields` v1). Tests: `TestWithDescriptorValidation`, `TestTransformDescriptors`.
- [x] Add bounded transform concurrency and cancellation. Evidence: `TransformBatch` with workers in [1,64], order-preserving result slots, input cloning, derived-context first-error cancellation, and panic isolation (panic → `ErrInvalidState` with value preserved, mirroring loader workers). Tests: `TestTransformBatch`, `TestTransformBatchPanicAndCancel`.
- [x] Add memory/disk cache abstraction with size limits, TTL/invalidation, and integrity metadata. Evidence: `BoundedMemoryCache` (entry + byte budgets via sizer, TTL with injectable clock, LRU eviction, oversize-entry rejection, `Delete` invalidation) and `DiskCache` (one file per entry named by SHA-256(key); header magic+expiry+length+SHA-256(payload); atomic temp+sync+rename writes; integrity verified on `Get` with corrupt entries evicted as misses; TTL persisted in header across restarts; access-order eviction by entries/bytes). Tests: bounded-cache LRU/byte/TTL/close/concurrency suites and disk round-trip/reopen/TTL/corruption/eviction suites.
- [x] Cache only data whose identity and transform versions are stable. Evidence: `CachedTransform` refuses undescribed transforms and any transform declaring `Deterministic=false` at construction; its key is SHA-256(descriptor name+version + sample fingerprint), so a version bump or content change cannot hit a stale entry (asserted by call-count tests). Tests: `TestCachedTransform` including the version-bump no-stale case.
- [x] Add content fingerprints without leaking sensitive dataset values. Evidence: `FingerprintSample` emits only the hex SHA-256 of a canonical typed encoding (sorted field names, length-prefixed keys/values, type tags; supported types enumerated in code and docs); unsupported types error naming the type only. Tests: `TestFingerprintSample` (stability across construction order, sensitivity to value changes, no secret substring in output, unsupported-type rejection).
- [x] Support preprocessed feature caches for expensive multimodal transforms. Evidence: `CachedTransform` composes with `DiskCache[Sample]` (codec supplied by caller) so expensive deterministic preprocessing is computed once per (descriptor version, content fingerprint) and reused across process restarts within entry/byte/TTL bounds; `TestCachedTransformOnDiskSurvivesReopen` proves the transform runs exactly once across a cache reopen. Boundary: the multimodal decoders themselves are T8.7 scope; this item delivers the cache substrate they will plug into.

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
