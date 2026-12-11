# Upgrade and migration notes

This page defines how consumers move between GoTorch versions. The current supported version is `v0.2.7`. Earlier published versions include `v0.2.5`, `v0.2.6`, `v1.0.0` (retracted) and its retract-only successor `v1.0.1` (also retracted; not a supported release), `v0.1.2`, `v0.1.2-rc`, and `v0.1.0-alpha.1`; two of those historical versions had version-identity defects described under [Historical version mismatches](#historical-version-mismatches-reconciled-in-t2542) below. The rules below apply to every later tag. Since `v1.0.1` was published (2026-12-09), Go `@latest` resolves to `v0.2.7`; the pkg.go.dev unversioned page may lag behind proxy resolution, so verify the resolved version with `go list -m` against the proxy rather than trusting that page's displayed version.

## Upgrade procedure

1. Pin the exact current version in `go.mod` and keep a copy of its release checksums.
2. Read the corresponding section of `CHANGELOG.md` and classify each change under [API stability](API_STABILITY.md).
3. Check [known limitations](KNOWN_LIMITATIONS.md) and the [support policy](SUPPORT_POLICY.md) for the target tag.
4. Run `go get github.com/adhitiad/gotorch@<tag>` with the exact immutable tag.
5. Rebuild and run the application tests. If the application uses optional OpenBLAS, SIMD or distributed transports, test each enabled build separately.
6. Verify downloaded release artifacts against `SHA256SUMS` as described in [release engineering](RELEASE_ENGINEERING.md).
7. Update generator outputs, fixtures and stored formats only when the target release documents a format change.

Do not upgrade by moving a tag, replacing an artifact or applying an unversioned snapshot. If a target version is withdrawn, use the advisory to select the corrected tag.

## Version rules that affect upgrades

| Change | Required response |
|---|---|
| Prerelease suffix change | Expect breaking changes; re-run all compatibility tests. |
| `v0.x` minor change | Treat supported APIs as potentially breaking; review migration notes. |
| `v0.x` patch change | Backward-compatible fix unless a security exception is documented. |
| `v1.x` minor change | Additive supported changes; deprecated surfaces remain available for the documented window. |
| `v1.x` patch change | Backward-compatible fix unless a security exception is documented. |
| Major change after `v1` | New `/vN` module path and explicit import rewrite. |

## Historical version mismatches (reconciled in T25.4.2)

The T25.4 audit (`docs/release/VERSION_AUDIT.md`) found that several early versions were published with defects that later tags cannot retroactively repair, because published version numbers and proxy records are immutable. No historical tag was moved, recreated, or deleted as part of the reconciliation; the defects and the consumer action for each are:

| Version | Historical defect | Consumer action |
|---|---|---|
| `v1.0.0` | Published prematurely as the first stable major release, then retracted. Retract directives in SemVer-lower releases (`v0.2.5`–`v0.2.7`) could not redirect `@latest` (the go command loads retracts only from the `@latest` version's `go.mod`), so unpinned resolution landed on `v1.0.0` until retract-only successor `v1.0.1` (2026-12-09) retracted both `v1.0.0` and itself. | Do not pin `v1.0.0` or `v1.0.1`. Pin the current supported release (`v0.2.7`, or a later supported release) explicitly. `@latest` now resolves to `v0.2.7` (verified with a clean consumer in TASK_26 T26.4); explicit requests for `v1.0.0`/`v1.0.1` still install but warn as retracted, and consumers already on `v1.0.0` are not auto-downgraded — run `go get github.com/adhitiad/gotorch@latest` or pin `v0.2.7`. |
| `v0.2.5` | Its tag commit failed the tag-triggered release verification on all three native platforms (fixture bytes, Windows formatter invocation, a SIMD dispatch test, one broken documentation link), so no release gate, GitHub Release, or workflow-triggered proxy request completed for it. The exported API surface of the `v0.2.6` tree is identical to this tag except for `gotorch.Version` itself. | Prefer `v0.2.7`, which contains the fixes. `v0.2.5` remains usable by explicit pin, but it was never a verified release. |
| `v0.1.2-rc` | The tag's commit still carried `gotorch.Version = "0.1.0-alpha.1"` (and the same in `Makefile`), its changelog had no section for it, and Linux verification failed, so the publish workflow never requested it from the proxy. | Do not use; superseded by `v0.1.2`. |
| `v0.1.0-alpha.1` | The tagged merge commit still carried `gotorch.Version = "0.0.0-dev"`, no `Makefile` version variable, and no changelog section, and it predated both release workflows. | Do not use; superseded by `v0.1.2`. |
| `v1.0.0` → current API | Relative to the `v1.0.0` tree, `training.NewTrainLoop`, `training.NewEvalLoop`, and `training.SaveResumePoint` gained trailing variadic option parameters (existing calls still compile), the internal-class `compiler.Place` gained a required policy parameter, and several format-version constants were bumped (distributed checkpoint, interop manifest, registry schema); consult the format notes below for which old-format readers are retained. | Recompile against the pinned version; update any `compiler.Place` call sites. Treat anything else from the `v1.0.0` tree as a different API generation: the current tree adds most of its exported surface after `v1.0.0`. |
| Pre-ruleset Git tags | The GitHub tags for `v0.1.0-alpha.1`, `v0.1.2-rc`, `v0.1.2`, and `v1.0.0` were deleted before the immutable-tag ruleset existed (created 2026-12-07). They were not recreated during reconciliation. | Historical versions remain downloadable by explicit pin from the Go module proxy (with checksum-database records); do not expect the GitHub tag or a GitHub Release to exist for them. |

From `v0.2.7` onward, the root `VERSION` file is the single source of truth, validated against `gotorch.Version` and the `Makefile` in CI, and every release tag is immutable under the repository tag ruleset; see the [versioning policy](../../release/VERSIONING.md).

## Source and API migrations

- When an exported identifier is renamed or removed, use the replacement named in the release notes. A `deprecated` contract is kept for at least one later minor release, or one major release after `v1.0.0`, before removal.
- Do not depend on unexported identifiers, implementation types, specific backend names, goroutine counts or dispatch heuristics. They are internal and may change in any release.
- `gotorch.Version` is the module version without the leading `v`. Applications that parse it must accept the SemVer prerelease suffix.
- Extension providers must recheck the descriptor API version after an upgrade. Recompile extensions against the target module version; a declaration is not permission to bypass core validation.
- The optional accelerator packages are `experimental` and opt-in. An upgrade may change their exported surfaces in a minor release, so pin the exact version and re-enable each build tag explicitly. The CPU-only build does not include them.
- CLI consumers must keep global flags before the command name and must handle documented text and JSON envelopes. Undocumented error strings are not contract fields.

## Format migrations

- Checkpoints use a versioned binary schema. Version `2` is current and remains readable for version `1` files. An unknown version returns `errs.ErrUnsupportedSerializationVersion`; re-export from the previous supported version instead of patching bytes.
- Native model containers declare version `1` plus a payload version and digests. A digest mismatch means corruption, not a format upgrade. Do not disable verification.
- ONNX accepts IR `7..10` and default-domain opset `7..22` with the operator table in [model interoperability](MODEL_INTEROP.md). Re-export a graph when its version or operator falls outside the target matrix.
- Compatibility manifests, Hugging Face metadata and sharded index subsets each have their own version constants. Check the published value before writing a generator; unknown versions are rejected.
- Serialized status labels such as `planned`, `experimental`, `supported` and `unsupported` are contracts. A passing fixture does not promote an `experimental` mapping.
- Compiler graphs: removing or renaming an operator, changing an operator's arity/dtype/attribute semantics, or changing value identity semantics requires an `IRVersion` bump; additive operator registration does not. Serialized Graph IR (format version 1, see [ADR-0017](../adr/0017-serialized-graph-ir.md)) decodes strictly: unknown versions fail with `errs.ErrUnsupportedSerializationVersion` and unknown fields are rejected, so even additive payload fields require a format bump. Re-export stored graphs with the previous supported version instead of patching bytes.
- `GraphID` is process-local and is not serialized as cross-process identity: a decoded graph receives a fresh `GraphID`. Use the serialized bytes or `Graph.Fingerprint()` for cross-process graph identity. Note the fingerprint is order-sensitive and excludes constant payloads, so it is an identity aid, not a content-addressed storage key for constants.
- Compile-cache entries (in-process only) are keyed semantically by fingerprint, IR/compiler/pass versions, precision policy, options, backend/kernel identity, devices, and workers. Any of those changing produces a miss, never silent reuse of a stale plan. Legacy graph-ID keys remain available in-process but do not interoperate with semantic entries; do not persist cache keys across processes or versions.
- Compiler execution-plan introspection returns defensive copies (`ExecutionPlan.Steps()`), so callers must re-read the plan instead of relying on mutating returned steps. The compiled execution path remains CPU-only (`CPUExecutor`, `Session`, `RunCPU`); per-operator executable status, including schema-valid dtypes that have no kernel coverage, is defined by the compatibility matrix in [COMPILER.md](COMPILER.md).

## Distributed and runtime migrations

- Distributed identity includes run, worker, rank, world size and membership epoch. A version change that alters identity rules requires every worker to restart with the same target version and a new membership epoch.
- Recreate transports with the target version's authenticator and limits. Do not mix an old transport with a new collective engine.
- Scheduler policies, worker counts and BLAS thread budgets are operational settings, not persisted state. Reapply them after upgrading and consult [CPU compute](CPU_COMPUTE.md) for thread coordination.
- Numerical output may differ after a backend change. Validate with operation tolerances rather than bitwise comparison.

## Main branch (unreleased)

These notes describe additive/behavioral changes on `main` that are not yet part of an immutable release tag:

- `src/generation`: `Generator.CachePolicy` and `PrefixCache` are optional. Existing code is unaffected when zero/nil. `PrefixCache` is safe only for forward functions that read/update KV cache state; do not enable it for full-recompute forward paths. `Generator.NumCacheLayers` (0 = legacy unlayered cache) sizes the per-stream cache when a forward function mirrors KV tensors into it. `Generator.BlockAllocator` (TASK_30 T30.2) is additive: when set, the per-stream cache uses block storage (`NewKVCacheWithBlockAllocator`), `Append` buys only the delta plus a rewritten tail block, prefix clones share block leases, and block-mode `Get` returns caller-owned materialized copies instead of the internal entry. `KVBlockAllocator.AcquireTensorBlock`/`TensorBlock` lease-pool is additive; `Stats` now counts metadata reservations plus tensor blocks (leased+pooled).
- `src/inference`: `TextGenerator.CachePolicy`/`PrefixCache` are optional pass-throughs; `LoadTextModelBundle` loads a declared decoder-only bundle end-to-end for the supported interop subset and now generates through the incremental KV-state forward (TASK_30 T30.1) with state mirrored into the generation cache, so prefix seeding reconstructs correctly. `TextBundleOptions.Quantize` applies post-load weight-only quantization to decoder-only Linear projectors. `GGUFGenerator` gained `Close()` to release its manual-forward stream state; `EvaluateBatchCompatibility` now defaults to the `kv-cache` layout and reports `sequential-incremental` execution. Additive in T30.3: `GGUFGenerator.InferFunc()`/`TextGenerator.InferFunc()` scheduler adapters, `ContinuousBatchConfig.ExecuteConcurrent` (opt-in concurrent batch execution; scheduler `ChunkPrefillTokens` now also caps batch tokens during grouping), and `PrefillChunkSize` options on `GGUFGeneratorOptions`/`TextGenerator` (negative values are now rejected by `generation.Generator`).
- Removed in the 2026-12-10 cleanup (no production callers; superseded by `RequestScheduler` worker grouping and `Generator.PrefillChunkSize`): `inference.CollectBatch`, `inference.BatchDecision`, `inference.RunBatchSequential`, `inference.ChunkPrefill`, `inference.GroupCompatible`, and `inference.BatchGroup`. Submit work through `RequestScheduler` and configure chunking via generator options instead.
- `transformer.NewTokenEmbedding` and `transformer.NewLMHead` gained a trailing required parameter (verified by the TASK_37 T37.3 API-compatibility re-run against `v0.2.7`, candidates attributed to committed history predating TASK_37): `NewTokenEmbedding(name, vocabulary, dimension, elementType, rng, skeleton bool)` and `NewLMHead(name, inDim, outDim, elementType, rng, weightStorage storage.Storage)`. Existing direct call sites must pass the new argument; prefer the descriptor/`DecoderOnlyModel` constructors when building full models.
- `training.SFTConfig.Packing` was removed in the TASK_34 SFT rewrite: delete `Packing:` fields from `SFTConfig` literals. Sequences are trained per example and sequences longer than `MaxSeqLength` are rejected before a step (never truncated); there is no packing option to re-enable.
- `src/gpu/opencl`: `DiscoverProbed` and `Diagnose` report OpenCL runtime/device probing results. `detected_probed` is not `executable_hardware_backend`; `Available()` remains false for execution.
- `src/inspect`: `EnvironmentInfo.Backends` is an additive snapshot field.

## Rollback

Tags published since the immutable-tag ruleset was created (2026-12-07) cannot be moved or deleted. Earlier tags that were deleted before the ruleset existed are not recreated; those versions remain available by explicit pin from the Go module proxy with their checksum-database records. To roll back, pin the previous supported version, rebuild with its checksums and file an advisory for the defective version. Never silently replace a published artifact. See [release process](../../../community/RELEASE_PROCESS.md).
