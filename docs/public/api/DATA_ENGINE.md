# Data engine contracts

This document records the implemented contract slice. [the project checklist](../README.md) remains the canonical status checklist. Sampling, batching, transforms, prefetch, cache and source interfaces, tokenizers, and instruction and preference schemas are implemented, plus JSONL/NDJSON and CSV streaming adapters; everything else is planned unless its checkbox is marked complete.

## Implemented: `src/data` contracts

### `Sample`

- A `Sample` is one dataset record with named fields. The zero value is a valid empty sample.
- `NewSample` copies the field map and rejects empty names and nil values with an error wrapping `errs.ErrInvalidArgument`.
- Field values are borrowed and read-only through `Sample`. The package does not clone arbitrary values or close them; callers must keep them valid while the sample is in use. `Clone` copies the field map, not the values.
- `Names` returns a fresh, lexicographically sorted slice. `Value` reports whether a field exists.

### `Dataset`

- `Dataset` is a finite, ordered, random-access collection: `Len` is non-negative and stable for the lifetime of the value.
- `At(ctx, index)` accepts `index` in `[0, Len)`, checks cancellation before reading, and returns a sample with an independent field map. Invalid indexes wrap `errs.ErrOutOfBounds`; a nil context wraps `errs.ErrInvalidArgument`; cancellation is returned as `ctx.Err`.
- Implementations must be safe for concurrent `Len` and `At` calls from bounded loader workers. Cancellation must not leave partial state.
- `Close` is idempotent. After close, `At` wraps `errs.ErrInvalidState`.

### `Sampler`

- `Sampler` maps an epoch position to a dataset index. It has no hidden mutable cursor: `Index(ctx, position)` is deterministic for a given configuration and seed and is safe for concurrent calls.
- `Len` is the non-negative number of positions in one epoch and may differ from `Dataset.Len`. `Index` accepts `position` in `[0, Len)`.
- Invalid positions wrap `errs.ErrOutOfBounds`; cancellation is returned as `ctx.Err`. Implementations do not mutate the dataset.

### `Batch`

- `Batch` is an ordered group of samples with the source dataset index for each sample. Samples and indices have identical lengths and at least one element.
- `NewBatch` copies both slices and rejects empty batches, length mismatches and negative indices. Their upper bound remains the producing dataset's responsibility.
- `Batch` is immutable through its public API. `At` returns a cloned sample plus its source index; `Samples` and `Indices` return fresh copies. A nil batch behaves as an empty batch and `At` on it wraps `errs.ErrInvalidState`.
- A batch does not own or close field values. Last-batch policies decide whether a partial batch is emitted; an empty batch is never constructed.

## Semantics shared by the contracts

- Ordinary invalid input returns an error that supports `errors.Is` against `errs` sentinels and never panics.
- Long-running public operations receive a `context.Context` as their first argument and honor cancellation at safe boundaries.
- Ownership is explicit: maps and slices crossing a constructor boundary are copied; arbitrary sample values are borrowed.
- Ownership and drop: Go has no deterministic destructors, so dropping is explicit. Producers own the values they put into samples; consumers must not close borrowed values. `TensorBatch`/`PackedTensorBatch` own their tensors and release them on `Close`. `CloseSampleValues(sample)` closes every `io.Closer` field value exactly once per distinct pointer (errors joined per field) — call it only for samples whose values the caller exclusively owns. A cache opted into `CloseEvictedValues` likewise closes owned `io.Closer` values deterministically on eviction, replacement, and cache close. Finalizer-based cleanup is never a correctness mechanism here.
- Concurrency safety is a property of the implementation, not of global state. Loader worker counts, prefetch queues, and the optional per-batch byte budget are bounded at construction (see Implemented prefetch).

## Dataset contracts and composition

The dataset surface is split into distinct contracts instead of one catch-all type:

- `RandomAccessDataset` — the finite random-access contract (`Len` known and stable, `At` by index). `MapDataset` is an alias: map-style access (index → sample) is exactly this method set, so no separate type exists.
- `StreamingDataset` — the forward-only sequential contract (`Source`): no random access, length generally unknown.
- `ShardAwareDataset` — a `Dataset` that can enumerate and open its shards (`NumShards`, `OpenShard`); `ConcatDataset` implements it with one shard per child (shards are the children themselves, shared ownership).
- `KnownLength` — optional interface for streaming sources that know their remaining count (`SourceLength(source)` reports `(remaining, true)` or `(0, false)`; `SliceSource` implements it, JSONL/CSV do not). Finite datasets always know their length via `Len`. Unknown-length streams are consumed sequentially or through the explicit bounded `NewSourceDataset` materialization — never implicitly in full.

Composition types are lazy views over child datasets (constructors read no samples except `FilteredDataset`'s one-time index scan described below):

- `ConcatDataset(children)` — children back to back with binary-search routing; also the shard-aware implementation.
- `SubsetDataset(parent, indices)` — validated position list (duplicates allowed); construction bounds-checks every index.
- `FilteredDataset(ctx, parent, predicate)` — scans the parent once at construction, retaining only kept indexes (samples are read transiently, never all retained beyond the index list).
- `MappedDataset(parent, transform)` — applies the transform per read.
- `InterleaveDataset(children)` — round-robin across children; construction precomputes per-position child/offset index tables (indexes only, no samples).
- `RepeatedDataset(parent, times)` — the parent repeated a bounded number of times with overflow-checked total length.

Shared composition semantics: `At` checks context, then the closed flag, then bounds; `Close` is idempotent at the composition level and closes every child exactly once (joined errors); concurrent `At` is safe exactly when the children are. Total lengths are overflow-checked at construction.

Dataset identity is opt-in metadata: `DatasetIdentity{Name, Version}` via the `IdentifiedDataset` interface, read uniformly by `DatasetIdentityOf`. Composition types derive their identity deterministically from child identities (and, for subset/filter/repeat, from the indices/count/times; for map, from the transform descriptor when present). The fallback for datasets without declared identity is type-based (`"unversioned"`) and weak — a composition of unidentified children distinguishes only child types, so declared identities are required for meaningful versioning.

## Implemented samplers

- `NewSequentialSampler(length)` emits dataset indexes in natural order. Length must be non-negative; zero is valid and emits no positions.
- `NewRandomSampler(length, seed)` builds one seeded permutation of `[0, length)` with a local `math/rand` source. The global RNG is never used, and the seed is exposed by `Seed`. `SetEpoch(epoch)` regenerates the permutation deterministically as `Permutation(seed+epoch)` (idempotent for the same epoch value; not safe concurrently with `Index`, call it between epochs), and `Epoch()` reports the current epoch. Checkpoint state is format v2 (seed + epoch); state written by older v1 files (no epoch) still decodes as epoch 0.
- Both samplers validate context and position, are safe for concurrent `Index` calls, and a nil sampler behaves as an empty sampler.
- Random order is deterministic for the same seed within one Go toolchain. Cross-version reproducibility of the underlying `math/rand` permutation algorithm is not guaranteed by checked-in fixtures in this package.
- Random sampler construction allocates an `int` slice of length positions; lengths that do not fit `int` are rejected with an error wrapping `errs.ErrShapeOverflow` before allocation.
- Weighted sampling: `NewWeightedReplacementSampler(weights, numSamples, seed)` precomputes `numSamples` independent draws proportional to non-negative finite weights (zero-weight items are never drawn); `NewWeightedPermutationSampler(weights, seed)` precomputes a weighted permutation of all items via Efraimidis–Spirakis keys `u^(1/w)` (zero-weight items sort last). Both validate weights (non-empty, finite, non-negative, at least one positive), support `SetEpoch`/`Epoch` exactly like `RandomSampler`, and implement `StatefulSampler` with their weights stored in state (restore requires identical weights, mode, and sample count).
- Distributed partitioning lives in `src/distributed` (`DistributedSampler`): contiguous or interleaved strategies over an optionally shuffled order, with the uneven remainder going to the earliest ranks (shard sizes differ by at most one) or dropped under `DropLast`. Rank, world size, and epoch are explicit; `SetEpoch` is idempotent (`effectiveSeed = baseSeed + epoch`) and sampler state v2 (identity + epoch + base seed, with v1 decode compatibility) embeds in distributed checkpoints. Changing world size mid-run is not resumable — sampler state carries world/rank identity and checkpoint-manifest validation rejects mismatched resume; restart with the new world instead. Per-rank final partial batches follow the local `Batcher` `KeepLast`/`DropLast` policy, and empty-window alignment for uneven shards is handled by the DDP trainer (see `DISTRIBUTED.md`).

## Implemented batching

- `NewBatcher(batchSize, policy, collate)` requires a positive size, one of `KeepLast` or `DropLast`, and a non-nil `CollateFunc`. The batcher holds no dataset, sampler or cursor, so one value can be reused across epochs and by concurrent workers.
- `BatchCount(samplerLen)` counts full batches and adds one partial batch only under `KeepLast`. `Batch(ctx, dataset, sampler, batchIndex)` resolves sampler positions, validates each dataset index, checks cancellation before every read, and passes the result to collate.
- `DefaultCollate` builds a `Batch` without transformation. A custom collate must not mutate its inputs; it receives ephemeral sample and index slices, and its result is checked for non-nil.
- If cancellation happens during a read, `ctx.Err` takes precedence over the underlying step error. Batch sizes that cannot fit `int` are rejected before allocation.

## Implemented tensor collates, ragged batches, packing, and length grouping

- `NumericFieldSpec{Name, DType, PadValue, Padding, MaxLength, Truncate}` declares one numeric field for tensor collation. `DType` must be Float32, Float64, or Int64; accepted Go values are `[]float32`/`[]float64` for float specs and `[]int64`/`[]int` for Int64. `Padding` is explicit per field (`PaddingRight` default, `PaddingLeft`); `MaxLength` with a `TruncationPolicy` (`end`/`start`/`none`, default `end`) caps each sequence before padding.
- `CollateNumericTensors(ctx, samples, indices, specs)` stacks each field into a contiguous `[batch, maxLen]` tensor plus an int64 mask tensor (1 = real token) and per-sample post-truncation lengths, and preserves the source `indices`. Empty sequences are rows of pure padding (an all-empty batch yields `[batch, 0]` tensors); missing fields, wrong Go types, duplicate spec names, and non-integral Int64 pad values are rejected, and partially built tensors are closed on error. The returned `TensorBatch` owns its tensors (`Close` releases them). The token collates above (`InstructionCollate`, `DPOCollate`, `PadEncoding`) already expose their padding side explicitly; the text token collates pad on the right.
- `PackNumericTensors(ctx, samples, indices, specs, maxTotalLength)` concatenates each field into a single `[1, total]` row without inter-sample padding, with cumulative `Offsets` and per-token `PositionIDs` (reset per sample) tensors; `maxTotalLength` > 0 hard-caps the packed length. This is the sequence-packing shape used by packed language-model training.
- `CollateRaggedNumeric` avoids padding entirely by producing one `ragged.Ragged` per float field (cumulative `Offsets`, concatenated `Values`, validated on construction). It accepts only Float32/Float64 specs because ragged storage is `[]float64`; use the padded tensor collate for Int64 fields.
- `LengthGroupedSampler(base, lengths)` is a bucketing sampler: epoch positions are stably sorted by declared per-position length (ties keep base order), then mapped through the base sampler, so fixed-size batches become length-homogeneous while the epoch remains a complete permutation of the base order — sample identity and source indices are preserved. Lengths must match the base sampler length exactly and be non-negative. It implements `StatefulSampler` when the base does (base state + lengths round-trip), enabling checkpoint resume of the grouped order.
- Sample identity convention: `SampleIDField` (`"sample_id"`) with `WithSampleID` (returns an annotated clone; input untouched) and `SampleID` (string/int64 only). `Batch.Indices` carries original positions through collation and transforms, and the distributed sampler in `src/distributed` partitions the same index space disjointly and completely across ranks (see `DISTRIBUTED.md`).
- Scope boundary: multimodal *decoding* (image/audio/video bytes to features) is T8.7 work. Until those adapters exist, image/audio/multimodal samples participate as flattened numeric fields (`[]float32` features) under the same specs, and text participates through the tokenizer collates.

## Implemented transforms

- `Transform.Apply(ctx, sample)` maps one sample to another without mutating the input. `TransformFunc` adapts a plain function; a nil function fails with `errs.ErrInvalidState`.
- `NewTransformChain(transforms...)` copies the transform slice and rejects nil or typed-nil elements. `Apply` clones before the first step, checks context before each step, clones between steps, and wraps step errors with the position. An empty chain is an identity clone; a nil chain fails with `errs.ErrInvalidState`.
- `RequireFields(names...)` is a validation transform that rejects missing or nil fields with `errs.ErrInvalidArgument`. Empty names are rejected at construction.
- `CollateWithTransform(transform, base)` applies a transform to each sample before the base collate. It passes a copied index slice to the base and leaves caller-owned samples and indices untouched. This is a composition helper, not a DataLoader.
- Identity and versioning: `TransformDescriptor{Name, Version, Deterministic}` carried by the `DescribedTransform` interface (`TransformDescriptor()`), attached with `WithDescriptor` and read with `DescriptorOf`. A descriptor is valid only with a non-empty name and version >= 1. `TransformChain` aggregates descriptors (composite name `transform-chain(a@1+b@2)`, maximum version, deterministic only if every member is); a chain containing an undescribed transform is itself undescribed. `RequireFields` carries the built-in descriptor `require-fields` v1 (deterministic). The `Deterministic` flag is a declaration by the transform author and gates caching.
- Bounded concurrency: `TransformBatch(ctx, samples, transform, workers)` applies one transform to many samples with `workers` in `[1, MaxTransformWorkers]` (64), preserving input order regardless of completion order. Inputs are cloned before transformation, the first error cancels the remaining work through a derived context, and a panicking transform is converted to an `errs.ErrInvalidState` pipeline error with the panic value preserved — the same isolation rule as loader workers.
- Caching transforms: `NewCachedTransform(transform, cache)` wraps a transform with a `Cache[Sample]`. It refuses transforms without a valid descriptor and non-deterministic transforms, because neither has a stable identity to key on. The cache key is SHA-256 over the descriptor name+version and `FingerprintSample(sample)`, so a version bump or any content change is a different key — stale or cross-version results cannot be served. Hits and stores pass clones, so callers cannot mutate cached samples.
- `FingerprintSample(sample)` returns the hex SHA-256 of a canonical typed encoding (field names sorted by `Sample.Names`, length-prefixed keys and values, type-tagged values). Supported value types: nil, string, []byte, bool, int, int64, float32, float64, []string, []int64, []float64; anything else is an error naming the type only. Only the digest is exposed — sample values themselves never appear in the output, so fingerprints are safe to use as cache keys or content identities for sensitive data.

## Implemented prefetch

- `NewDataLoader(batcher, dataset, sampler, workers, prefetch)` validates typed-nil inputs, `workers` in `[1, MaxWorkers]` (64), and `prefetch` in `[0, MaxPrefetch]` (1024). It owns no goroutine or channel until `Iterate` is called and never closes the caller's dataset. `NewDataLoaderWithOptions` accepts `LoaderOptions` (ordering mode and an optional per-batch byte budget); `NewDataLoader` is the deterministic, unbudgeted default.
- `Iterate(ctx)` starts exactly `workers` worker goroutines plus one dispatcher goroutine. The jobs channel holds `prefetch` batch indexes, the result channel holds `workers` results, and the ordered channel holds `workers + prefetch` batches. At most `workers + prefetch` batches are in flight — this bounded window is the backpressure mechanism: workers cannot run ahead of the consumer by more than the window.
- Ordering is explicit: `OrderingDeterministic` (default) reorders results by batch index in the dispatcher, so output order does not depend on worker completion order; `OrderingUnordered` yields batches in completion order for consumers that do not care about sequence. `Next(ctx)` returns batches, `io.EOF` at the end, `ctx.Err` on cancellation, or the first worker error.
- Worker panics from dataset, sampler, or collate code are isolated: the worker recovers, converts the panic (value preserved for diagnosis) into a pipeline error wrapping `errs.ErrInvalidState`, and fails the pipeline through the normal first-error path instead of crashing the process. Workers are stateless per job, so recovery cannot corrupt shared pipeline state.
- `Close` cancels the derived context and waits for every goroutine to exit. It is idempotent. `Next` after `Close` returns an error wrapping `errs.ErrInvalidState`, unless a stored pipeline error (worker failure or cancellation) already exists, which takes precedence. A cancelled read reports cancellation consistently on later `Next` calls. `Next` returns promptly on cancellation even if a dataset read is blocked; `Close` remains the synchronization point that waits for in-flight reads to finish, so a read that ignores its context delays `Close` until it returns (goroutines cannot be killed safely).
- Optional memory budget: `LoaderOptions.MaxBatchBytes` with a caller-provided `EstimateSampleBytes` rejects any produced batch whose estimated size exceeds the limit (estimation stops at the first excess; estimator errors and negative estimates fail the pipeline). The budget is off by default; in-flight count remains bounded by `workers + prefetch` regardless.
- There is no pinned-memory transfer abstraction: no pinned backend capability exists in the core, so prefetch is goroutines and channels over ordinary host memory. A pinned path must not be added until a real backend capability exists to bind to.

## Implemented cache and source interfaces

- `Cache[V]` is a context-aware key/value contract with `Get`, `Put`, `Delete`, `Len` and `Close`. `NewMemoryCache[V](capacity)` provides a bounded LRU implementation: positive capacity, empty-key rejection, concurrent-safe access, idempotent close, and `errs.ErrInvalidState` after close.
- `NewBoundedMemoryCache[V](CacheOptions, CacheSizer[V])` adds byte and TTL bounds on top of the same LRU discipline: `MaxEntries` (required positive), `MaxBytes` (0 = unlimited; positive requires a sizer, and an entry larger than the budget is rejected rather than stored), and `TTL` (0 = no expiry; expired entries are misses and are purged lazily on access). `CacheOptions.Now` injects the clock for deterministic TTL testing. Eviction is least-recently-used by entries and bytes together; `Delete` is the invalidation operation. With `CacheOptions.CloseEvictedValues`, values implementing `io.Closer` are closed deterministically when evicted, replaced, or when the cache closes — enable it only when the cache exclusively owns its values (re-putting the same closer instance is unsupported with the option on); it is off by default, where eviction only drops references.
- `NewDiskCache[V](root, CacheOptions, CacheCodec[V])` is the persistent counterpart: one file per entry named by the SHA-256 of the key, containing a header (magic, expiry, payload length, SHA-256 of payload) followed by the codec payload. Writes are atomic (temp file + sync + rename) and eviction removes least-recently-accessed files until entry/byte bounds hold. `Get` verifies magic, length, and digest — a corrupt or undecodable entry is evicted and reported as a miss so callers can recompute it. TTL expiry is stored in the header and survives restarts; `Close` keeps entry files for the next instance on the same root. Entry/byte accounting uses on-disk file size. Together with `CachedTransform`, this is the preprocessed-feature cache: expensive deterministic preprocessing (tokenization, normalization, feature extraction) is computed once per (descriptor version, content fingerprint) and reused across process restarts within the configured bounds.
- `Source` is a sequential reader with `Next(ctx) (Sample, error)` returning `io.EOF` at the end. `SliceSource` is a finite implementation that clones its input and output samples; it keeps a position and must be consumed by one goroutine.
- `NewSourceDataset(ctx, source, maxSamples)` materializes at most `maxSamples` samples into a bounded, concurrency-safe `Dataset` usable by `Batcher` and `DataLoader`. The limit must fit `int`; unread samples remain in the source, which the caller still owns. This is explicit materialization, not an infinite streaming adapter.
- JSONL/NDJSON and CSV streaming adapters are implemented below (Implemented streaming adapters); Parquet and Arrow are not claimed (see the format status table there).

## Verification coverage

- Determinism: the same random seed yields the same batch order across runs with different worker counts.
- Failure: a failing dataset or transform stops the pipeline, propagates a sentinel error, and leaves no active worker reads.
- Cancellation: cancellation before `Iterate` and during a blocked read returns `ctx.Err` without hanging; repeated `Close` is safe.
- Resource bounds: channel capacities, in-flight limit, maximum concurrent reads, and total submitted batches are checked against the configured worker and prefetch limits.
- Robustness (T8.2): worker panic isolation, deterministic vs unordered delivery under a delayed first batch, per-batch byte-budget enforcement, clean early-close semantics, cancellation against a context-ignoring slow source, and concurrent iterators over one loader.

## Implemented benchmarks

- `BenchmarkSequentialSamplerIndex` and `BenchmarkRandomSamplerIndex`: per-index lookup latency and allocations. Both report 0 B/op and 0 allocs/op for steady-state lookups.
- `BenchmarkBatchConstruction` and `BenchmarkBatchAt`: batch build and per-position read cost, with bytes and allocations per sample.
- `BenchmarkTransformChainApply`: end-to-end chain apply cost, including defensive clones between steps.
- `BenchmarkCacheGet` and `BenchmarkCachePut`: LRU cache hit path cost.
- `BenchmarkBatcherPipeline`: sampler-to-batch pipeline cost per batch.
- `BenchmarkDataLoaderThroughput`: full prefetch pipeline throughput across repeated epochs, including iterator restart on `io.EOF`.
- `BenchmarkSampleClone` and `BenchmarkNewSample`: per-sample copy and construction cost.
- All benchmarks report `ns/op`, `MB/s`, `B/op`, and `allocs/op` via `-benchmem`. Results are stable across repeated runs on the same machine; no checked-in reference vectors are required because these are performance characterizations, not numerical correctness tests.
- T8.9 (`src/data/benchmark_t89_test.go`): `BenchmarkJSONLRecordsPerSec` (`records/sec`), `BenchmarkTokenizerTokensPerSec` (`tokens/sec`), `BenchmarkTransformThroughput` (`transforms/sec` lewat `TransformBatch`), `BenchmarkBoundedMemoryCacheHitRate` (`cache-hit-rate` pola hit/miss terkontrol), `BenchmarkDataLoaderWorkerScaling` (sub-benchmark workers=1/2/4 dengan `queue-depth` dan `samples/sec`) untuk profiling skala worker/queue, dan `BenchmarkDataLoaderWaitTime` (`wait-ns/batch`, latensi `Next()` yang terlihat konsumen). Semua melaporkan `allocs/op` dan `peak-heap-bytes` (heap proses global yang disampling, bukan profil heap per-operasi).
- T8.9 stress (`src/data/stress_t89_test.go`): rekaman JSONL besar mendekati batas (diterima) dan di atas batas (ditolak), storage lambat/object-store open dengan pembatalan timeout, konsumen konkuren pada loader terpisah (hasil lengkap), dan rekaman CSV besar valid; melengkapi stress existing (slow/cancel/early-close/concurrent iterators/resource bounds).

## Implemented tokenizers

- `Tokenizer` interface: `Encode(ctx, text)`, `EncodeBatch(ctx, texts)`, `Decode(ctx, ids)`, `VocabSize`, `SpecialTokens`, `ID(token)`, and `Token(id)`. All public operations take `context.Context` as the first argument and honor cancellation. Implementations must be deterministic and safe for concurrent calls.
- `Encoding` holds `IDs`, `Tokens`, `Offsets` (character `[start, end)`), and `SpecialTokensMask`, all with equal length. Slices are defensively copied on construction and on read; `Clone` produces an independent encoding. `HasSpecial` reports whether any special token is present.
- Special token names are defined as constants (`[BOS]`, `[EOS]`, `[UNK]`, `[PAD]`, `[CLS]`, `[SEP]`, `[MASK]`). `DefaultSpecialIDs` returns a stable reserved ID map (0..6); implementations may use different IDs as long as they are documented and consistent between `Encode` and `Decode`.
- `NewByteTokenizer` is a deterministic reference tokenizer: one ID per byte (7..262), BOS prepended and EOS appended on encode, BOS/EOS/PAD/UNK skipped on decode, and IDs outside `[0, 262]` rejected with `errs.ErrOutOfBounds`.
- `TokenizerFunc` adapts a plain encode/decode function pair into a `Tokenizer`, validating constructor inputs (non-nil functions, positive vocab size, unique in-range special IDs).
- `NewCharLevelBPETokenizer(vocabSize, special)` and `NewByteLevelBPETokenizer(vocabSize, special)` create BPE tokenizers. `Train(texts, vocabSize)` builds the vocabulary and merge rules deterministically. `Encode` applies merges in rank order until no more merges are possible; `Decode` concatenates token strings (validating UTF-8 for byte-level). `ID`/`Token` provide bidirectional token-ID lookup.
- `NewWordPieceTokenizer(byteLevel, special)` implements WordPiece (mirip BERT) dengan pencocokan terpanjang terlebih dahulu dan awalan `##` untuk subkata lanjutan. `Train` membangun kosakata secara deterministik dari frekuensi pasangan. `NewWordPieceTokenizerWithVocab` memungkinkan pemasangan kosakata langsung untuk uji kompatibilitas.
- `NewUnigramTokenizer(byteLevel, special)` implements SentencePiece/Unigram gaya dengan model bahasa unigram (log probabilitas per potongan) dan pemotongan melalui pemrograman dinamis untuk memaksimalkan jumlah log probabilitas. Awalan `_` menandai potongan awal kata (gaya SentencePiece). `NewUnigramTokenizerWithVocab` memungkinkan pemasangan kosakata dan probabilitas langsung untuk uji kompatibilitas.
- Invalid input wraps existing `errs` sentinels and supports `errors.Is`; cancellation is returned as `ctx.Err`. A nil or untrained tokenizer fails with `errs.ErrInvalidState`.

## Implemented tokenizer integration and modality adapters

- `TokenizeText(ctx, tokenizer, text)` produces a stable `TokenizedText` (text, token IDs, token strings, character offsets, all-true attention mask, special-token mask) with `Validate()` enforcing equal slice lengths and `SequenceLength()` equal to the token count. `ToSample()` exposes those as `text`/`token_ids`/`attention_mask`/`special_mask`/`token_offsets`/`sequence_length` fields for the collates above. Tokenization itself never pads; padding remains the collate's job.
- Model binding is explicit and dependency-free: `ValidateTokenizer(tokenizer, TokenizerRequirements{VocabSize, RequiredSpecials})` checks the tokenizer's vocab size against the requirement (feed it `VocabularySize` from the TASK_6 model configuration/manifest for the target architecture) and that every required special token is registered with an ID inside `[0, VocabSize)`.
- Images (standard-library PNG/JPEG/GIF only): `DecodeImage(r, ImageDecodeOptions)` bounds input bytes (default 32 MiB, enforced while reading) and pixels/dimensions before returning an `image.Image`. `PreprocessImage(ctx, img, ImagePreprocessOptions)` applies deterministic center-crop, nearest-neighbor resize, optional grayscale, and optional unit-range scaling, emitting `pixels` (`[]float32`, HWC or HW row-major), dimensions, channel count, mode, and source dimensions. `DecodeAndPreprocessImage` composes the two.
- Audio (WAV PCM parsed directly, no codec dependency): `DecodeWAV(r, AudioDecodeOptions)` accepts PCM integer 8/16/24/32-bit and float32 WAV with byte/frame limits, unknown chunks skipped, truncations and unsupported formats rejected distinctly. `ResampleAudio` performs deterministic linear-interpolation resampling per channel. `SegmentAudio` cuts segments at a hop size with optional zero-padding of the final partial segment, and `AudioSegmentSample`/`AudioFeatures` expose samples plus `start_frame`, `start_time_seconds`, `duration_seconds`, `rms`, `peak`, and mono-mixdown `zero_crossing_rate`.
- Video is supported as *frame sequences*, not compressed video codecs (no H.264-class decoder exists within the allowed dependencies): `LoadFrameSequence(ctx, dir, FrameSequenceOptions)` loads sorted PNG/JPEG/GIF files from a directory with per-frame decode limits, a frame-count cap (default 1024, excess is an error rather than silent truncation), and FPS-derived millisecond timestamps. `SampleFrames` applies stride sampling preserving timestamps; `FramesToSamples` preprocesses frames into samples carrying `frame_index` and `timestamp_ms`.
- Multimodal pairing: `PairSample(base, media, modality)` merges a base sample with a media sample under a `<modality>_` field prefix (fields already carrying that prefix keep their names), records `modality`, copies known alignment metadata as `media_*` fields (`timestamp_ms`, `start_time_seconds`, `duration_seconds`, `sample_rate`), and rejects pairs whose `sample_id` values both exist and differ. Text remains the base modality; image/audio/video samples pair under their own modality names.
- Fixtures: `src/data/testdata/multimodal/` holds tiny deterministic fixtures (4×4 PNG, three 2×2 frames, a 0.25 s 440 Hz WAV tone, and a two-row `manifest.jsonl`) exercised end-to-end by `TestMultimodalFixtureDatasetEndToEnd`: manifest → object store → tokenize + image preprocess → pair → numeric tensor collate. All fixture generation is standard-library deterministic and small enough for regular CI.

## Implemented tokenizer asset parsing (tokenizer asset parsing)

- `TokenizerConfig` holds the loaded tokenizer assets: `Vocab` (token string -> ID), `IDToVocab` (inverse), `Merges` (BPE merge rules ranked), `MergeIndex` (pair -> merge index), `AddedTokens` (extra tokens with metadata), `SpecialTokens` (name -> token string), and `Source` (directory). All fields optional; nil means the asset was not available.
- `NewTokenizerConfig` creates an empty configuration. `Len`/`VocabSize` report vocabulary size; `HasMerges`, `HasAddedTokens`, `HasSpecialTokens` report asset availability.
- `FromDirectory(dir)` loads all available tokenizer assets from a directory: `vocab.json`, `vocab.txt`, `merges.txt`, `added_tokens.json`, `special_tokens_map.json`, and `tokenizer_config.json`. Missing files are skipped; at least one vocabulary file is expected for a useful config.
- `FromFiles(vocabJSON, vocabTXT, mergesTXT, addedTokensJSON, specialTokensMapJSON)` builds a config from individual file paths; empty paths are skipped, and at least one vocabulary file is required.
- `VocabJSON` supports both a flat map `{"token": id}` and a wrapper `{"vocab": {"token": id}}`. `VocabTXT` reads one token per line with line-number IDs; blank lines and `#` comments are skipped. `MergesTXT` reads `left right` pairs with `#` comments skipped; `#version:` header lines are ignored. `AddedTokensJSON` supports both a list of objects and a token->ID map. `SpecialTokensMapJSON` reads name->token pairs. `TokenizerConfigJSON` extracts `special_tokens_map` from a full tokenizer config.
- `SpecialTokenID(name)`, `TokenForID(id)`, and `IDForToken(token)` provide bidirectional lookups; all return zero values for missing entries on nil configs. `SortedVocab` returns tokens in lexicographic order for deterministic testing.
- `Validate(ctx)` checks consistency: special tokens and added tokens must exist in the vocabulary, and merge rule IDs must resolve to known tokens. Invalid input wraps existing `errs` sentinels and supports `errors.Is`; cancellation is returned as `ctx.Err`.

## Implemented instruction and preference schemas

- `InstructionSample` represents one SFT training record with `Instruction`, `Input`, and `Output` fields. `NewInstructionSample` validates that instruction and output are non-empty. `SampleText` produces a formatted text ready for tokenization.
- `PreferenceSample` represents one DPO/PPO training record with `Prompt`, `Chosen`, and `Rejected` fields. `NewPreferenceSample` validates that all three fields are non-empty. `ChosenText` and `RejectedText` produce combined prompt+response text.
- `DatasetSchema` defines `SchemaInstruction` and `SchemaPreference` with `IsValid` and `String` methods.
- `TruncationPolicy` defines `TruncateEnd`, `TruncateStart`, and `TruncateNone`. `Truncate(ids, max, policy)` truncates token ID sequences to a maximum length, returning a defensive copy; `TruncateNone` rejects overflowing sequences with an error.
- `MaskType` defines `MaskCausal`, `MaskBidirectional`, and `MaskLoss`. `CausalMask(n)`, `BidirectionalMask(n)`, and `LossMask(n, excludeIndices...)` generate attention/loss masks.
- `InstructionCollate` implements SFT collation: encodes instruction+input+output, truncates to `maxLen`, pads with PAD ID, and produces a loss mask active only on output tokens. Samples must have `instruction`, `input`, and `output` fields.
- `DPOCollate` implements DPO collation: encodes chosen and rejected separately, truncates, pads, and produces loss masks for both. Samples must have `prompt`, `chosen`, and `rejected` fields.
- `SortIndices(indices)` returns a sorted copy for deterministic comparison. `ValidateSchema(schema, sample)` checks required fields per schema.
- Invalid input wraps existing `errs` sentinels and supports `errors.Is`; cancellation is returned as `ctx.Err`.

## Implemented schema registry

- `Schema` is a versioned field definition: `Name`, `Version` (>= 1), and `Fields` (`FieldSpec{Name, Kind, Required}`), with kinds `any`, `string`, `int64`, `float64`, `bool`, `string_slice`, `int64_slice`, and `float64_slice` (empty kind means `any`). `Schema.Validate(sample)` checks required-field presence and value kinds; undeclared fields are ignored.
- `SchemaRegistry` is a concurrent-safe registry keyed by name and version: `Register` validates shape (non-empty name, positive version, at least one field, unique field names, known kinds) and rejects duplicate name+version; `Get(name, version)`, `Latest(name)`, and sorted `Names()` return defensive copies.
- `DefaultSchemaRegistry()` pre-registers the existing instruction and preference schemas as version 1, so registry validation and the older `ValidateSchema` presence check describe the same two record shapes.

## Implemented streaming adapters (`JSONL/NDJSON` and `CSV`)

- `JSONLSource` reads newline-delimited JSON records from a file or `io.Reader`. Each line must be a JSON object; keys become sample field names. Empty lines are skipped; malformed JSON returns `errs.ErrInvalidArgument` with the line number.
- `CSVSource` reads CSV from a file or `io.Reader`. The first row is the header (field names); subsequent rows become samples with header-to-value mapping. Supports quoted fields and variable column counts (missing columns become empty strings).
- `NewJSONLSource(path)` and `NewCSVSource(path)` open files; `NewJSONLSourceFromReader(r)` and `NewCSVSourceFromReader(r)` wrap any `io.Reader`. File handles are closed on `Close`.
- Both implement `Source` (`Next(ctx) (Sample, error)` returning `io.EOF` at end, `Close` idempoten). Context cancellation is honored before every read.
- Integration: `NewSourceDataset(ctx, source, maxSamples)` materializes either source into a bounded `Dataset` usable by `Batcher` and `DataLoader`.
- Delivery semantics are at-least-once by default. `JSONLSource.StreamPosition()` snapshots the next-record byte offset and emitted-record count at record boundaries; resuming from a snapshot (via `Seek` on seekable sources, or `SkipSamples` re-reading and discarding on non-seekable ones) re-delivers records processed after the snapshot was taken, so duplicates are bounded by the work since the last committed snapshot. Exactly-once delivery is a consumer composition property — it holds only when the consumer commits its output and the stream offset atomically (for example in the same checkpoint); the library provides the snapshot/seek primitives and does not claim automatic exactly-once for external sinks.
- Hardening bounds (all enforced before a sample is produced): JSONL lines are capped at 1 MiB, records at 4096 fields, keys and string values (including nested) at 256 KiB, nesting depth 32, and 16,384 value nodes per record, with UTF-8 validation of the whole line and recursively of keys/strings; malformed JSON errors carry the line number. CSV is capped at 4096 columns and 1 MiB per field with a 4 MiB total per record, header and field values must be valid UTF-8, and empty header names are rejected. Context is re-checked per line/record read; a read already blocked inside the underlying reader still cannot be interrupted until it returns.
- Resumable streaming: file-backed `JSONLSource` implements `SeekableSource` — `ByteOffset()` returns the exact byte position of the next record and `Seek(ctx, offset)` resumes there (used to restart from a recorded offset after reopening the file). Reader-based sources return `errs.ErrUnsupportedOperation` from `Seek`. `CSVSource` deliberately does not implement `SeekableSource`: `encoding/csv` reads ahead through a buffered reader, so byte offsets are not stable, and resume would require reparsing the header from byte 0.
- Compression: `NewCompressedReader(r, CompressedReaderOptions{Format, MaxDecompressedBytes})` wraps a reader with `gzip` decoding (standard library only) or `none`, and caps total decompressed bytes (default `DefaultMaxDecompressedBytes`, 1 GiB) so a small compressed payload cannot expand without bound; reads past the cap fail with `errs.ErrInvalidArgument`. Compose it under `NewJSONLSourceFromReader`/`NewCSVSourceFromReader` (or an object-store reader) to read `.jsonl.gz` data; closing the wrapped reader closes the chain. Unknown formats, negative limits, and corrupt gzip headers are rejected at construction.
- Object storage: `ObjectStore` is the pluggable blob interface (`Open(ctx, key) (io.ReadCloser, error)`), so local files, in-memory stores (tests), and future remote backends share one path with no mandatory cloud dependency in the core. `LocalObjectStore(root)` is the shipped filesystem implementation: keys must be relative slash paths — absolute, volume-qualified, backslash-containing, NUL-containing, or `..`-escaping keys are rejected, directories cannot be opened, and containment under the root is rechecked after joining. `NewJSONLSourceFromObject` and `NewCSVSourceFromObject` open through any `ObjectStore` and own the returned reader.
- Writers (round-trip partners of the readers): `WriteJSONL(w, samples)` marshals each sample as one JSON object line (deterministic key order, line limit enforced) and `WriteCSV(w, fields, samples)` writes a header plus one row per sample (missing fields become empty columns; numbers/bools are formatted canonically). Both return the written sample count and wrap write failures with the sample position where applicable.

### Format status

| Format | Status | Reader/writer | Bounds and notes |
|---|---|---|---|
| In-memory (`Dataset`, `SliceSource`) | Implemented | Reader via `Dataset`/`Source`; writers above produce JSONL/CSV files | Bounded by `NewSourceDataset` materialization limit |
| JSONL/NDJSON | Implemented | Reader + `WriteJSONL` writer | 1 MiB line, 4096 fields, depth/node/UTF-8 validation; file-backed seek/resume |
| CSV | Implemented | Reader + `WriteCSV` writer | 4096 columns, 1 MiB/field, 4 MiB/record, UTF-8 validation; not seekable |
| Gzip transport | Implemented (read side) | Reader wrapper only; write plain and compress at file level | Total decompressed byte cap (default 1 GiB) |
| Parquet | Not adopted | — | The supply-chain policy allows only `purego` and `golang.org/x/sys`; adopting a Parquet library requires a dependency and license review first |
| Arrow IPC / record batches | Not adopted as a format | `Batch` is the in-memory record batch | Same dependency policy as Parquet |
| Memory-mapped sources | Deferred | — | No standard-library cross-platform mmap in the allowed dependencies; seekable file streaming covers the resume use case |
| Remote object storage | Interface only | `ObjectStore` + `LocalObjectStore` | Cloud SDK backends are downstream implementations of the same interface, not core dependencies |

## Implemented dataset formatter and normalizer (off-task)

- `DatasetFormatter` transforms a `Sample` into a structured `Sample` containing only the declared fields in a fixed order. Required fields are validated; optional missing fields are dropped. Fields can be registered as text or numeric for downstream normalization.
- `DatasetNormalizer` computes per-column statistics (min, max, mean, std, count) from a `Dataset` and normalizes all numeric columns using `MinMax` (to [0,1]), `ZScore` (mean=0, std=1), or `None` (no change). Text columns are normalized using `LowerCase`, `TrimSpaces`, and/or `CollapseWhitespace`. All slices are defensively copied; context cancellation is honored before every read.
- `FormatDataset(ctx, dataset, formatter)` applies a formatter to every sample in a dataset and returns a slice of formatted samples.
- Invalid input wraps existing `errs` sentinels and supports `errors.Is`; cancellation is returned as `ctx.Err`.

## Implemented dataset manifests, catalog, and security

- `DatasetManifest` adalah manifest JSON berversi (`FormatVersion=1`) yang mengikat identitas dataset (`Name`, `Version`), `Source` (kind/uri/key/format/encoding), `Splits`, referensi skema (`SchemaName`/`SchemaVersion`), encoding/kompresi, `Shards` (id/split/key/record_count/size_bytes/checksums), checksum manifest, metadata lisensi, provenance, trust policy, limits, dan metadata privasi/retensi. `Validate()` menolak format tak didukung, nama/versi kosong atau tidak aman, source kind kosong, split/shard duplikat, referensi shard split yang tidak dikenal, key shard yang tidak lolos validasi path relatif, ukuran/count negatif, checksum tidak valid, dan pelanggaran trust policy.
- Checksum dan provenance dipisahkan: `ManifestChecksum` memverifikasi integritas bit (`sha256` hex, diverifikasi oleh `VerifySHA256` dengan batas byte); `ManifestProvenance` mencatat asal (`SourceSystem`, `Publisher`, `DatasetURI`, `Revision`, `CollectedAt`, `Notes`) dan tidak dianggap bukti integritas. `TrustPolicy` mengevaluasi kepercayaan secara eksplisit (wajib provenance/checksum, allow-list source kind/publisher); `AllowUnverified` hanya boleh dipakai sebagai override eksplisit dan didokumentasikan sebagai bypass kebijakan.
- Katalog/adaptor: `LocalDatasetCatalog` menyimpan manifest tervalidasi di layout lokal `<root>/<name>/<version>.manifest.json` dengan batas ukuran baca, path yang divalidasi, dan listing identitas terurut. `ManifestResolver`/`DatasetCatalog` adalah kontrak adaptor; `ObjectStoreManifestResolver` membaca manifest melalui `ObjectStore` yang sudah ada (tanpa SDK cloud di core), dan `OpenManifestShard` membuka shard object-store hanya untuk key relatif yang aman. `ReadManifestFromObjectStore`/`EnsureManifestTrusted` adalah helper eksplisit untuk alur baca+validasi.
- Keamanan path/ekstraksi: `ValidateRelativePath` menolak path kosong, absolut, bervolume, backslash, NUL, atau traversal (`.`/`..`). `SafeJoin` memastikan hasil tetap di dalam root. `SafeExtractTarGzip` dan `SafeExtractZip` mengekstrak dengan batas jumlah file/total byte/byte per entri, menolak symlink/hardlink/tipe entri tak didukung dan path traversal; ekstraksi gagal bersih dengan error `ErrInvalidArgument` untuk input berbahaya.
- Batas input: `DatasetLimits` merekam batas terstruktur (`MaxCompressedBytes`, `MaxUncompressedBytes`, `MaxRecords`, `MaxRecordBytes`, `MaxFieldBytes`, `MaxNestedDepth`, `MaxImagePixels`, `MaxImageDimension`) dan divalidasi non-negatif. `LimitedSource`/`CountSourceRecords` menegakkan batas jumlah record; `DatasetLimits.ApplyToImageDecode` menerapkan batas gambar ke `ImageDecodeOptions` yang sudah ada; batas JSONL/CSV/gzip/audio/video tetap ditegakkan oleh parser/adaptor masing-masing dan manifest limits dipakai sebagai kontrak/guard konfigurasi.
- Privasi dan retensi: `PrivacyRetentionPolicy` mencatat apakah data mengandung data pribadi/sensitif, kebijakan retensi, apakah cache diizinkan, dan kelas field yang boleh masuk log (`LogFields`, mis. `none`/`ids-only`/`metadata`). Fingerprint cache (`FingerprintSample`) hanya menyimpan digest SHA-256 atas encoding kanonis (bukan nilai mentah), cache disk/memori punya batas ukuran/TTL/invalidation, dan pipeline sebaiknya tidak menulis nilai field sensitif ke log; kebijakan retensi cache/log harus mengikuti metadata manifest dan kebijakan organisasi.

## Planned, not yet implemented

The following are roadmap items and must not be assumed available because the contracts exist: Parquet and Arrow adapters (not adopted — see the format status table above), cloud object-store/Hugging Face Hub network backends (the core ships `ObjectStore`/`ManifestResolver` interfaces, a local filesystem object store, a local manifest catalog, and an object-store manifest resolver; no cloud SDK or Hub network client), and memory-mapped sources. See [the project checklist](../README.md) for their task IDs and acceptance gates.
