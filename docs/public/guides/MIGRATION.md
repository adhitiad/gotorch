# Upgrade and migration notes

This page defines how consumers move between GoTorch versions. The current version is `v0.2.5`; earlier immutable tags include `v0.1.0-alpha.1` and the `v0.1.2-rc` release candidate. The rules below apply to every later tag.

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

- `src/generation`: `Generator.CachePolicy` and `PrefixCache` are optional. Existing code is unaffected when zero/nil. `PrefixCache` is safe only for forward functions that read/update KV cache state; do not enable it for full-recompute forward paths.
- `src/inference`: `TextGenerator.CachePolicy`/`PrefixCache` are optional pass-throughs; `LoadTextModelBundle` loads a declared decoder-only bundle end-to-end for the supported interop subset (full-recompute forward path, no transformer-internal KV reuse). `TextBundleOptions.Quantize` applies post-load weight-only quantization to decoder-only Linear projectors.
- `src/gpu/opencl`: `DiscoverProbed` and `Diagnose` report OpenCL runtime/device probing results. `detected_probed` is not `executable_hardware_backend`; `Available()` remains false for execution.
- `src/inspect`: `EnvironmentInfo.Backends` is an additive snapshot field.

## Rollback

Immutable tags remain available. To roll back, pin the previous supported tag, rebuild with its checksums and file an advisory for the defective version. Never silently replace a published artifact. See [release process](../../../community/RELEASE_PROCESS.md).
