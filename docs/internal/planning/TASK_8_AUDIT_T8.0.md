# TASK 8 — Data engine baseline audit (T8.0)

> **Scope:** `src/data` (dataset/sample/sampler/batcher/collate/transforms/sources/cache/tokenizers/schemas), its checkpoint integration in `src/training` and `src/distributed`, tests, and the public contract in `docs/public/api/DATA_ENGINE.md`. **Method:** read the implementing code and tests, ran the package tests and benchmarks on this host (Windows AMD64, Ryzen 5 5600G, Go 1.27.4, 2026-12-06). This audit records what exists, what is only planned, and the gaps T8.1–T8.9 must close. It changes no code.

## Evidence levels used below

- **E0** — planned only; no code (or code exists but is never exercised).
- **E1** — implemented, but tests are thin, single-purpose, or the contract is partly implicit.
- **E2** — implemented with unit tests in `src/data` (single process).
- **E3** — additionally exercised across processes, through training integration, or by the full race-detector run.

## 1. Inventory

### 1.1 Core contracts (E2)

- `Sample` (`sample.go`): named `any` fields in a map; `NewSample` copies the map and rejects empty names/nil values; values are **borrowed** (not cloned, not closed by the package); `Clone` copies the map only. Zero value is a valid empty sample.
- `Dataset` (`contract.go`): finite random-access only — `Len` stable/non-negative, `At(ctx,index)` with bounds + cancellation checks, concurrent-safe `At`/`Len` required of implementations, idempotent `Close`, post-close `At` wraps `ErrInvalidState`.
- `Sampler` (`contract.go`): stateless `Index(ctx,position)` mapping; no hidden cursor; deterministic per configuration/seed; concurrent-safe.
- `Batch` (`batch.go`): ordered samples + source indices, immutable via API, never empty.
- The only production `Dataset` implementation is `boundedDataset` behind `NewSourceDataset` (see 1.5). Training-side test fixtures define their own slice dataset. **There is no composition type** (concat/subset/filter/map/interleave/repeat): a grep for those names in `src/data` finds nothing (gap G1).

### 1.2 Samplers and batching (E2; distributed sampler E3)

- `SequentialSampler` and `RandomSampler` (seeded `math/rand` permutation, materialized `[]int` order — O(n) memory, overflow-checked before allocation). Both immutable and concurrency-safe; nil behaves as empty.
- `Batcher`: fixed batch size only, `KeepLast`/`DropLast` last-batch policy, `BatchCount` arithmetic, per-read context checks with ctx-error precedence (`stepError`). No length-aware/bucketed batching (G3/G9).
- `DefaultCollate` is identity batching; custom collate receives ephemeral slices and must not mutate inputs.

### 1.3 DataLoader and prefetch (E2)

`NewDataLoader(batcher, dataset, sampler, workers, prefetch)` bounds everything countable: `workers ∈ [1,64]`, `prefetch ∈ [0,1024]`. `Iterate` starts exactly `workers` goroutines + 1 dispatcher; jobs channel = `prefetch`, results = `workers` slots, ordered = `workers+prefetch`, so at most `workers+prefetch` batches are in flight. The dispatcher reorders by batch index, so output order is worker-completion-independent (deterministic ordering is the only mode; there is no explicit unordered mode). `Close` cancels the derived context and waits (`sync.WaitGroup`); `Next` after cancellation consistently returns the stored error; first worker error wins. The iterator is single-consumer by contract. The loader never closes the caller's dataset and holds no goroutine before `Iterate`.

Memory caveat (G4): bounds are in **batches**, not bytes. In-flight memory = (workers+prefetch) × batch sizes, and sample field values are borrowed `any` — there is no byte budget anywhere in the loader.

### 1.4 Collate, padding, masks, schemas (E2)

- `InstructionSample` / `PreferenceSample` with non-empty validation; `DatasetSchema` has exactly two values (`SchemaInstruction`, `SchemaPreference`); `ValidateSchema` checks **field presence only** — no types, no versioning (G8).
- `TruncationPolicy` (`end`/`start`/`none`) shared by `Truncate` and `TruncateEncoding` (alignment-preserving across ids/tokens/offsets/mask).
- `PadEncoding(enc, padID, maxLen, rightPad)` makes padding side explicit and returns the attention mask; padding never truncates.
- `CausalMask`, `BidirectionalMask`, `LossMask` helpers exist as plain slices.
- `InstructionCollate` (SFT) and `DPOCollate` (preference) tokenize with a `data.Tokenizer`, truncate, pad, and emit loss masks. There is **no tensor-producing collate** in this package (batches stay `[]Sample`; tensorization happens in `src/training`), **no ragged/nested collate**, **no packing/bucketing** (G9), and **no data-layer PPO/reward schema or collate** — `PPOSample`/`RewardPair` are training-side structs built by callers (G16).
- `Batch.Indices` preserves source positions through collate; there is no stable sample-ID field contract beyond dataset index (G9).

### 1.5 Sources and storage formats (E2; formats beyond in-memory are the two below)

- `Source` is sequential-only (`Next` → `io.EOF`). `SliceSource` is single-consumer and clones in/out.
- `NewSourceDataset(ctx, source, maxSamples)` materializes at most `maxSamples` samples into a bounded concurrent-safe `Dataset`; the limit must fit `int`; unread samples stay in the caller-owned source (not closed). This is the **only** bridge from streaming to random access, and it is explicit materialization — there is no lazy streaming `Dataset` and no resumable offset (G2/G13).
- `JSONLSource` (file or `io.Reader`): scanner buffer 64 KiB→1 MiB line cap; ≤4096 fields; field names and top-level string values ≤256 KiB; malformed JSON errors carry the line number; empty lines skipped (G6: nested arrays/objects are bounded only by the 1 MiB line cap).
- `CSVSource` (file or reader): header = field names (trimmed, non-empty, ≤4096 columns, header fields ≤1 MiB); `FieldsPerRecord=-1`, `LazyQuotes=true`; missing trailing columns become `""`; per-field 1 MiB check happens **after** the record is already read into memory by `encoding/csv` (G5).
- Cancellation in both sources is checked **before** each read; a blocked `Scan`/`Read` on a slow reader is not interrupted mid-read (G5).
- **Absent (E0):** Parquet, Arrow, record batches, memory-mapped sources, compression (no gzip/zstd readers), remote/object storage, HF Hub adapters. `offsets.go` is tokenizer-offset plumbing, not source seeking.

### 1.6 Transforms and cache (E1–E2)

- `Transform`/`TransformFunc`, `TransformChain` (defensive clone before/between steps, context check per step, position-wrapped errors), `RequireFields` validation transform, `CollateWithTransform` composition helper. Application is synchronous per sample inside collate; there is no transform pipeline with bounded concurrency, versioning, or fingerprinting (G10).
- `DatasetFormatter` projects samples onto declared fields in fixed order; `DatasetNormalizer` computes whole-dataset column statistics (min/max/mean/std/count) and applies MinMax/ZScore/None + text operations — both date from off-task work and **materialize dataset-wide statistics** (relevant to G4/G10).
- `Cache[V]` interface + `MemoryCache`: entry-count-bounded concurrent LRU (positive capacity, empty-key rejection, `ErrInvalidState` after close). No byte budget, no TTL/invalidation, no disk tier, no integrity/fingerprint metadata (G11).

### 1.7 Tokenizers (E2, text only)

- `Tokenizer` interface (`Encode`, `EncodeBatch`, `Decode`, `VocabSize`, `SpecialTokens`, `ID`, `Token`); `Encoding` defensively copies ids/tokens/offsets/special-mask and reports `HasSpecial`. Special tokens `[BOS][EOS][UNK][PAD][CLS][SEP][MASK]` with `DefaultSpecialIDs` 0..6.
- Implementations: `ByteTokenizer` (reference, byte-per-ID), `BPETokenizer` (char/byte-level constructors, deterministic `Train`), `WordPieceTokenizer` (longest-match, `##` continuations, `WithVocab` constructor), `UnigramTokenizer` (log-prob DP decoding, `WithVocab` constructor), `TokenizerFunc` adapter.
- `TokenizerConfig` asset parsing (`FromDirectory`/`FromFiles`): `vocab.json` (flat or wrapped), `vocab.txt`, `merges.txt`, `added_tokens.json`, `special_tokens_map.json`, `tokenizer_config.json`; `Validate(ctx)` cross-checks special/added/merge references; `NewTokenizerFromConfig(cfg, algorithm)` builds a tokenizer from assets.
- **Absent:** image/audio/video decode/resize/resample/segment adapters and multimodal pairing (G12). No binding to a TASK_6 compatibility manifest exists in this package; `NewTokenizerFromConfig` takes a free-form algorithm string.

### 1.8 Checkpoint integration (E2/E3, from TASK_7)

- `data.StatefulSampler` (`sampler_state.go`, format v1, 29 bytes: magic+version+kind+length+seed) is implemented by `RandomSampler` (seed+permutation rebuilt on restore; length must match; validate-before-mutate) and `SequentialSampler` (validation only). Exact-size decode; foreign versions rejected with `ErrUnsupportedSerializationVersion`.
- Training checkpoint v3 embeds sampler bytes via `Checkpoint.WithSamplerState`; `RestoreSampler` restores them and explicitly returns `ErrUnsupportedOperation` when absent; `RestoreAll` rolls back on failure. Both recipes pass a `data.StatefulSampler` and record/restore it (equivalence-tested in TASK_7).
- The distributed sampler has its **own** state format (`src/distributed/sampler.go`, magic `GDSSMPST`, v2 55 bytes with epoch+baseSeed, v1 39-byte decode compatibility), embeddable in `DistributedCheckpoint` metadata under `sampler_state` (≤1 MiB). It is not the same format as `data.StatefulSampler` state — two sampler-state formats coexist (note for T8.5 harmonization).
- **Not checkpointed:** dataset/source cursor. `sampler_state.go` documents that skipping already-consumed positions is the resume caller's job (checkpoint step). Streaming resume does not exist (G13).

### 1.9 Tests and benchmarks (E2)

31 test files with 200+ `Test`/`Fuzz`/`Benchmark` functions, including: contract/bounds tests per component, loader determinism across worker counts, cancellation-before/during-read, source fuzz targets (`source_fuzz_test.go`: JSONL/CSV hostile inputs), tokenizer training round-trips (BPE/WordPiece/Unigram), sampler-state round-trips and mismatch rejection, collate loss-mask correctness. The package is clean under the full `-race ./...` run of 2026-12-06.

## 2. Measured performance (this host, medians of 3, `-benchtime=300ms`)

Benchmarks live in `src/data/benchmark_test.go` (11 benchmarks). Absolute ns/op carries a ~12 µs harness floor (context/timer handling per iteration in these fixtures), so use the numbers for same-fixture regression comparison, not as isolated unit costs:

| Benchmark | Median ns/op | B/op | allocs/op |
|---|---:|---:|---:|
| Sequential/Random sampler `Index` | ~12.1 µs | 0 | 0 |
| `Sample.Clone` / `NewSample` | ~11.9 µs / ~12.2 µs | 0 / 352 | 0 / 3 |
| Transform chain apply | 13.1 µs | 2,498 | 21 |
| Cache get / put | ~11.9 µs / ~12.1 µs | 16 | 1 |
| Batcher pipeline (sampler→batch) | 24.6 µs | 11,861 | 70 |
| DataLoader throughput (prefetch pipeline) | 41.1 µs (0.78 MB/s fixture) | 11,883 | 69 |

Queue depth is configuration-derived, not measured at runtime: in-flight batches ≤ workers+prefetch (loader.go channels). There is no runtime queue-depth or wait-time metric exported today (T8.9 gap).

## 3. Cancellation behavior summary

- `Dataset.At`, `Sampler.Index`, `Batcher.Batch` (per read), transforms (per step), cache ops, tokenizer ops, `NewSourceDataset` (per sample): check context at safe boundaries; cancellation returns `ctx.Err()`.
- `Batcher` gives ctx errors precedence over step errors; `DataLoader` stores the first failure and cancels the derived pipeline context; `Close` waits for all goroutines (`WaitGroup`), so early consumer exit does not leak workers (tested).
- Sources check context before each `Next` read but cannot interrupt a blocked underlying read (G5). `SliceSource`/`boundedDataset` are in-memory and effectively instantaneous.

## 4. Sample field schemas → consumers

| Sample fields (source) | Producer | Consumer |
|---|---|---|
| `x`, `y` (`[]float64`) | caller fixtures | `training.MLPRegressor` via DataLoader fields `x`/`y` |
| `input_ids`, `target_ids` (`[]int64`) | caller / SFT collate tokenization | `training.CollectSFTSamples` → `SFTTrainer`, `TransformerRecipe` |
| `instruction`, `input`, `output` (strings) | `InstructionSample` / datasets | `InstructionCollate` → tokenized SFT fields + loss mask |
| `prompt`, `chosen`, `rejected` (strings) | `PreferenceSample` | `DPOCollate` → `chosen_input_ids`/`chosen_loss_mask`/`rejected_input_ids`/`rejected_loss_mask` |
| `chosen_*`, `rejected_*` (ids+mask) | `DPOCollate` | `training.CollectDPOSamples` → `DPOTrainer` |
| `prompt_ids`, `response_ids`, reward | **no data-layer schema** — caller-built | `training.PPOSample` (training-side struct) |
| arbitrary named fields | JSONL/CSV sources, slices | `DatasetFormatter`/`DatasetNormalizer`, `RequireFields`, user transforms |

Field values are `any`; type errors surface at the consuming boundary (e.g. `CollectDPOSamples` type-asserts ids/masks and rejects mismatches explicitly), not at the data layer.

## 5. Gap register (input to T8.1–T8.9)

- **G1** No dataset composition types (concat/subset/filter/map/interleave/repeat) and no streaming `Dataset`; only `boundedDataset` materialization exists. → T8.1
- **G2** No resumable/seekable streaming; `NewSourceDataset` reads a bounded prefix and discards position. → T8.1/T8.3
- **G3** No weighted/bucket sampling and no length-aware batching; `Batcher` is fixed-size only. `RandomSampler` materializes the full permutation. → T8.5/T8.4
- **G4** No byte budgets anywhere: loader in-flight memory scales with sample sizes; cache is entry-count only; normalizer materializes whole-dataset statistics. → T8.2/T8.6
- **G5** JSONL/CSV `Next` checks cancellation only between reads; CSV per-field limits are enforced after the record is read. → T8.3
- **G6** JSONL limits cover keys and top-level string values; nested structures are bounded only by the 1 MiB line cap. → T8.3
- **G7** No Parquet/Arrow/mmap/compression/remote-storage adapters and no dependency/license review records. → T8.3
- **G8** No dataset identity/version/manifest/registry/provenance; schema validation is field-presence only with no types or versions. → T8.8/T8.3
- **G9** No tensor-producing, ragged/nested, packing, or bucketing collate in `src/data`; batches remain `[]Sample` and tensorization is the consumer's job; no stable sample-ID contract beyond `Batch.Indices`. → T8.4
- **G10** Transforms are synchronous per-sample with no versioning, fingerprinting, or cache integration; formatter/normalizer are off-task additions without pipeline contracts. → T8.6
- **G11** Cache has no TTL, disk tier, byte budget, or integrity metadata. → T8.6
- **G12** Text tokenizers only; no image/audio/video preprocessing adapters and no TASK_6 compatibility-manifest binding. → T8.7
- **G13** Checkpointing covers sampler construction state only (two divergent formats: `data` v1 vs `distributed` v2); dataset/source position is not resumable. → T8.5/T8.3
- **G14** Public doc drift: `DATA_ENGINE.md` still contains a stale “JSONL/NDJSON and CSV readers remain separate planned adapters” sentence (contradicted by its own implemented section) and an outdated “bounded by later tasks” note. → T8.9
- **G15** `RandomSampler` reproducibility rests on `math/rand` `Perm` stability for a fixed Go toolchain; there are no checked-in cross-version reference fixtures (already noted in `DATA_ENGINE.md`). → T8.5
- **G16** No data-layer schema/collate for PPO reward samples; `PPOSample`/`RewardPair` live only in `src/training`. → T8.4/T8.7 boundary decision

## 6. Readiness summary

The implemented slice (contracts, sequential/random samplers, fixed-size batcher, bounded prefetch loader, JSONL/CSV sources with limits, text tokenizers with asset parsing, LRU cache, sampler checkpoint state, instruction/preference collates) is E2 throughout and race-clean. Everything T8.1–T8.9 adds beyond that slice is currently E0 except where TASK_7 already shipped pieces (sampler state/checkpoint embedding, DPOCollate validation) — those are credited above and in `TASK_8.md` T8.5/T8.4 evidence when those items are executed, not double-counted here.
