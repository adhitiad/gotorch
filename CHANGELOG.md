# Changelog

All notable changes will be documented here.

## Unreleased

Work on `main` that is not yet part of an immutable release tag. On the next release-prep commit, the relevant content moves into a dated `[X.Y.Z]` section below (see `.github/scripts/generate-changelog.ps1` and `docs/release/VERSIONING.md`).

### Added

- End-to-end qualification, competitive validation, and platform qualification for the TASK_32–TASK_36 capability subset (TASK_37 T37.0–T37.3): pinned SmolLM2 SafeTensors load/tokenizer parity, compiled-decoder parity suites, bounded model-backed SFT and LoRA tiers (env-gated pinned fixture), GGUF Q6_K packed execution with identical tokens vs the dense reference, and Windows-native plus Linux-WSL2 execution evidence (Linux ARM64 cross-build locally; native ARM64 runtime evidence is the committed-tree CI matrix). Records: `docs/internal/audit/TASK_37_AUDIT_T37.0.md`, `TASK_37_QUALIFICATION_T37.1.md`, `TASK_37_PERFORMANCE_T37.2.md`, `TASK_37_PLATFORM_T37.3.md`. No public API was added or changed by this qualification work.
- Isolated external benchmark harnesses under `tools/` (outside the Go module, never imported by Go code): `tensorflow-benchmark/` (TensorFlow 2.22.0), `candle-benchmark/` (candle-core 0.11.1), `burn-benchmark/` (burn 0.19.0, NdArray CPU), retained raw Go collector artifacts under `gotorch-benchmark/inputs/`, a spec-matched PyTorch/TensorFlow MLP training-step workload, and a pinned-SmolLM2 PyTorch inference workload gated on the same output tokens as the Go path. Per-workload medians with dispersion and a capability-gap matrix are published in the T37.2 audit record; no overall framework ranking is claimed, and the measured GoTorch Pure Go reference backend wins no common kernel workload on the interim single-host dirty-tree measurements.
- Env-gated pinned-SmolLM2 inference timing test (`TestSmolLM2PinnedInferenceTimingT37` in `src/interop`) separating load stages, prompt forward, and greedy steps.
- TASK_43 T43.2–T43.4 evidence pass over the TASK_38 adapters and TASK_40 migrations: corpus-backed lifecycle conformance, tensor/tied-weight parity, classified cross-format round-trips (lossless/lossy/no-writer), `CorpusCompatibilityMatrix()` L2 rows linked to resolving evidence anchors, a retained-artifact competitive-evidence gate over the TASK_37 measurements, and a whole-core pickle/fuzz/docs security gate. No support level was promoted (matrix maximum remains L4; all adapter statuses remain `experimental`). Records: `docs/internal/audit/TASK_43_CONFORMANCE_T43.2.md`, `TASK_43_COMPETITIVE_T43.3.md`, `TASK_43_SECURITY_T43.4.md`.

### Changed

- Migration notes (`docs/public/guides/MIGRATION.md`, Main branch section) now document two previously undocumented intentional API changes found by the TASK_37 T37.3 compatibility re-run against `v0.2.7`: the trailing required parameters of `transformer.NewTokenEmbedding` (`skeleton bool`) and `transformer.NewLMHead` (`weightStorage`), and the removal of `training.SFTConfig.Packing`. The README status/limitations summary was reconciled to the same evidence (Q6_K decoding, TASK_25 T25.5–T25.7 completion, current CI runs).

- Module-resolution anomaly A1 closed (TASK_26; published 2026-12-09 as retract-only `v1.0.1`, see the `[1.0.1]` section below): `go get @latest` and unpinned upgrades now resolve to `v0.2.7` instead of retracted `v1.0.0`, verified with a clean external consumer against `proxy.golang.org` (TASK_26 §6, T26.4). Explicit pins of `v1.0.0`/`v1.0.1` still install but warn as retracted; consumers pinned to `v1.0.0` are not auto-downgraded. The release version validator now also rejects retract directives that sit above the development core, releases that do not exceed every other retracted version, and a `BASE_REF` pointing at a retracted version.

### Fixed

- ONNX executor ownership/lifecycle (T25.5): each `Run` now uses a fresh per-run value store and closes its retained input/initializer handles and intermediates before returning (previously leaked on every run), returned outputs are caller-owned retained handles instead of executor-internal ones, `Close` is terminal and idempotent with `Run` after `Close` failing as `ErrInvalidState`, and concurrent `Run` calls remain safe via serialized single-flight execution. See `docs/runtime/ONNX_EXECUTOR_LIFECYCLE.md`.
- Batched MatMul backend compatibility (T25.6): explicit backend capability matrix and conformance suite for rank≥3 broadcasting, shape/dtype/layout rejection, special values, and registry/executor fallback decisions; the ONNX executor now falls back explicitly to the internal Pure Go reference (counted via `FallbackCount()`) when the caller's backend does not support a concrete invocation such as batched MatMul, instead of failing the node. See `docs/backend/BATCHED_MATMUL.md`.

## [1.0.1] - 2026-12-09

> **RETRACTION-ONLY — not a supported release.** This version exists only to carry `retract` directives in its `go.mod` (TASK_26); the release pipeline marks its GitHub Release as a prerelease from the marker above. Do not pin `v1.0.1` or the retracted `v1.0.0`. Use `v0.2.7` (or a later supported release) explicitly: once `v1.0.1` is published, Go `@latest` resolution excludes both retracted versions and resolves to `v0.2.7`, and explicit requests for `v1.0.0`/`v1.0.1` still install but warn that the version was retracted by the module author. Consumers already pinned to `v1.0.0` are not downgraded automatically; run `go get github.com/adhitiad/gotorch@latest` or pin `v0.2.7` explicitly.

### Changed

- `go.mod` retract block now retracts `v1.0.0` (published prematurely; use `v0.2.7`) and `v1.0.1` itself (contains retractions only), following the Go Modules Reference pattern for a premature `v1.0.0`. A retract directive only takes effect from the `@latest` version's `go.mod`, so the previous directives in SemVer-lower releases (`v0.2.5`–`v0.2.7`) could not redirect `@latest` (audit anomaly A1). No API release is made by this version: the work in `Unreleased` above remains unreleased and belongs to the next numbered supported release.

## [0.2.7] - 2026-12-09

> Stable release succeeding candidate `v0.2.7-rc.1`, which proved the hardened release pipeline end-to-end on 2026-12-09 (see `docs/release/CANDIDATE_RELEASE_REPORT.md` and `docs/release/CROSS_PLATFORM_READINESS.md`). Pin this version explicitly; `@latest` still resolves to the retracted `v1.0.0` (see below).

No exported API changes since `v0.2.6` except the `gotorch.Version` constant itself (verified with `.github/scripts/check-api-compat.ps1` against tag `v0.2.6`).

### Changed

- Release pipeline hardening since `v0.2.6`: the `validate-release` gate in both tag-triggered workflows (tag format, signature/trusted signer, `VERSION`/`gotorch.Version`/module-path consistency, target-commit and branch checks, clean-tree and SHA pinning) before any testing, build, or publication job runs; the artifacts job now checks out the validated commit SHA explicitly.
- The release publish job stages uniquely named assets (`<command>-<target>`) with a rewritten `SHA256SUMS` so uploads cannot collide across platforms, and marks prerelease tags as GitHub prereleases.

### Fixed

- The polyglot fixture test now compares the fixture's declared minimum runtime against the release core of `gotorch.Version`, so development-form trees (`<core>-dev`) pass consistently. The checked-in polyglot fixture was regenerated with `min_runtime_version` set to the `0.2.7` release core (only that manifest field changed).

## [0.2.6] - 2026-12-09

> **Pin this version explicitly.** `go get github.com/adhitiad/gotorch@latest` still resolves to the retracted `v1.0.0` (see the `[1.0.0]` notice below and the T25.4.0 audit, anomaly A1). Always select a concrete version such as `v0.2.6`; do not rely on `@latest` or on an unpinned upgrade.

The Added list below is cumulative since `v0.1.2`. Most of it was already present in the `v0.2.5` tag commit (see that section's retroactive note); the actual delta from `v0.2.5` to `v0.2.6` is the versioning reconciliation and the Fixed list. The exported API surface is unchanged from the `v0.2.5` tag commit except for the `gotorch.Version` constant itself (verified with `.github/scripts/check-api-compat.ps1` against `7db1bc2`).

### Added

- Advanced subsystem completion: compiler workstream (TASK_5), transformer/LLM/multimodal engine (TASK_6), training and distributed learning (TASK_7), data engine with manifest and streaming sources (TASK_8), and production inference/deployment workflow (TASK_9).
- Developer ecosystem and model hub (TASK_10): hub auth/cache/fetcher/modelcard/source packages, registry v2 inspection and validation in the CLI, and an end-to-end bundle example.
- PyTorch compatibility and migration subset (TASK_11): GGUF/GGML reader subset, GPTQ/AWQ/EXL2 dequantizers, and PyTorch artifact conversion/training-checkpoint semantics — within the documented subsets only; `.pt`/`.pth`/`.pkl` GoTorch bundles are not `torch.load` compatible.
- Competitive benchmark and performance validation (TASK_12, T12.0–T12.7 complete): reproducible collector emitting `results.json` (`gotorch-benchmark/1`), regression compare and gate, scheduled baselines per platform, an isolated PyTorch comparison harness, and public performance-report generation.
- Release artifacts now include `sbom.spdx.json` (SPDX 2.3 module inventory generated by `.github/scripts/generate-sbom.ps1`), covered by `SHA256SUMS` and recorded in `manifest.json`. An SBOM is an inventory, not a signature.
- Operability surface: payload-free diagnostics snapshots and correlation-ID helpers in `src/inspect` (`CollectDiagnostics`, `ValidateCorrelationID`, context propagation), documented with structured-log field rules, redaction guidance, and runbooks in `docs/public/guides/OPERABILITY.md`.
- Polyglot interoperability (TASK_24): versioned language-responsibility and negotiation contracts in `src/polyglot`, registry manifest schema 2 interchange profile (tensor schemas, operator requirements with opsets, tokenizer interchange metadata, conversion reports; schema 1 remains readable), the bounded `adapterproto` wire protocol, a pinned external Python export workflow with a checked-in fixture, and an optional process-isolated Rust matmul worker behind `compute.RemoteBackend` with Pure Go fallback. The default build and local inference require neither Python nor Rust.
- Memory residency completion: independent mapped-storage handles, bounded mapping windows, lazy per-parameter materialization, separated heap/mapped budgets, and native platform verification including the Linux ARM64 CI job.
- Versioning integrity (T25.4): a root-level `VERSION` file is now the single source of truth for the project version, with `gotorch.Version` and the `Makefile` default validated against it by `.github/scripts/check-version-consistency.ps1` in CI and in the release preflight; the policy, immutable-tag rules, and major-module-path rule are documented in `docs/release/VERSIONING.md`, based on the full version-history audit in `docs/release/VERSION_AUDIT.md`.
- The tag-triggered release workflow now creates the GitHub Release with an explicit repository reference and marks prerelease tags as prereleases, so the published release notes and assets match the tagged changelog section.

### Changed

- Scheduled stress checks now measure `main` by default (workflow ref aligned with the benchmark collector); branch policy is aligned across CI triggers and agent instructions with `main` as the default target.
- Data path safety now rejects `:` forms cross-platform (Windows drive and ADS forms such as `C:/x` were previously accepted on Linux).
- Security hardening: the secure TCP transport now rejects a nil or no-op authenticator fail-closed, and `DefaultSecureTransportConfig` no longer supplies an accept-all authenticator. Authenticators must be supplied explicitly by the deployment; the explicit local opt-in remains `AllowInsecure`.
- Fuzz coverage documentation completed: 34 tracked targets across 12 packages are now listed in the security review.
- Registry import now persists the imported model manifest as `registry-manifest.json` in the published model directory and points `Entry.Manifest` at it, so provenance and interchange fields survive publication instead of being dropped.
- No physical accelerator backend is promoted in this unreleased line: GPU remains a host-memory reference path and TPU/NPU remain contracts, with hardware-free CI and Pure Go fallback verified across Windows AMD64, Linux AMD64, and Linux ARM64.

### Fixed

- Tokenizer fixture bytes are now canonical LF (226 bytes) on every platform, matching the manifest and tokenizer metadata digests, with a CRLF regression test; this was one of the failures that made the `v0.2.5` tag commit unverifiable on Linux.
- Windows release verification uses the bounded-batch formatter instead of a single all-files `gofmt` invocation that exceeded the Windows command-line limit.
- Dispatch tests assert stable semantic results rather than backend-specific ordering where ordering is not contractual, and pass on Linux AMD64 and Linux ARM64 in the ordinary Go CI suite.
- Repaired the broken relative audit link that failed documentation validation on the `v0.2.5` tag commit, and synchronized the canonical release/roadmap checklists, README status, and public capability boundaries with the audited state.

## [0.2.5] - 2026-12-09

> Retroactive reconciliation (T25.4.2): this section was added after the tag was published, during the T25.4 version audit. It was not part of the tagged commit and was never published as release notes. No GitHub Release exists for `v0.2.5`, then or now. Superseded by `[0.2.6]` above; pin `v0.2.6` or later.

- Renumbered the then-current `main` tree from `1.0.0` to `0.2.5` (`f7401af`, version strings only) and added the `retract v1.0.0` directive to `go.mod` (`7db1bc2`). The code content of the tag is the `main` tree of 2026-12-09, including the TASK_14–TASK_24 work listed cumulatively under `[0.2.6]`; it is not a re-issue of the `[1.0.0]` tree.
- The tag commit failed its tag-triggered release verification on Windows AMD64, Linux AMD64, and Linux ARM64 (fixture size, Windows formatter invocation, SIMD dispatch test, and one broken documentation link; runs `48243970740` and `48243970687`), so no release gate, artifacts, GitHub Release, or workflow-triggered proxy request ever completed for this tag. The version remains downloadable from the Go module proxy by explicit pin, because the proxy had already fetched it outside the workflow.

## [1.0.0] - 2026-12-01

> **RETRACTED — do not use.** This version was published prematurely and is retracted by the `retract v1.0.0` directive in `go.mod` (present since `v0.2.5`). Do not pin `v1.0.0`. Use `v0.2.6` or later, selected explicitly: `@latest` and unpinned upgrades still resolve to `v1.0.0` because the retracting release is lower in SemVer precedence than `v1.0.0` (audit anomaly A1 in `docs/release/VERSION_AUDIT.md`). The text below is the preserved historical record of what was claimed at publication, not current guidance. Note also that `1.0.0-rc` existed only as a `gotorch.Version` value in commit `bb23613`; it was never tagged or published.

### Accelerator support matrix (explicit)

The following accelerator combinations are declared for v1.0.0. All are opt-in, experimental, and hardware-free; the Pure Go CPU path remains the mandatory reference and never requires an accelerator.

| Accelerator           | Build tag     | Package   | Platforms                                       | Capability declarations                                                                                                                       | Kernel execution                           | Status       |
| --------------------- | ------------- | --------- | ----------------------------------------------- | --------------------------------------------------------------------------------------------------------------------------------------------- | ------------------------------------------ | ------------ |
| GPU reference backend | `gotorch_gpu` | `src/gpu` | Windows AMD64, Linux AMD64, Linux ARM64 (cross) | FP32, FP64 elementwise, reduce, matmul                                                                                                        | Reference kernels on host byte buffers     | Experimental |
| TPU adapter           | `gotorch_tpu` | `src/tpu` | Windows AMD64, Linux AMD64, Linux ARM64 (cross) | FP16, BF16, Int8, MatrixMultiply, SparseMatMul, EmbeddingLookup, DynamicShapes                                                                | None (discovery, coverage, placement only) | Experimental |
| NPU adapter           | `gotorch_npu` | `src/npu` | Windows AMD64, Linux AMD64, Linux ARM64 (cross) | FP16, Int8, Int4, TensorCore, MatrixMultiply, Convolution, QuantizedInt8, QuantizedInt4, NeuralNetwork, VisionAcceleration, AudioAcceleration | None (discovery, coverage, placement only) | Experimental |

**Supported combinations (hardware-free, opt-in, experimental):**

- Core CPU only (no build tags) — Pure Go reference, all platforms
- Core + GPU reference (`gotorch_gpu`) — Windows AMD64, Linux AMD64, Linux ARM64
- Core + TPU adapter (`gotorch_tpu`) — Windows AMD64, Linux AMD64, Linux ARM64
- Core + NPU adapter (`gotorch_npu`) — Windows AMD64, Linux AMD64, Linux ARM64
- Core + GPU + TPU + NPU (all tags together) — Windows AMD64, Linux AMD64, Linux ARM64

**Unsupported / not declared combinations:**

- Any physical GPU kernel execution (CUDA, DirectML, Metal, ROCm, Vulkan) — no vendor runtime is loaded or probed
- Any physical TPU/NPU kernel execution — adapters return static descriptors only
- Implicit device selection or environment-variable-based discovery — all devices must be explicitly configured
- Mixed precision on GPU without explicit `PrecisionPolicy` declaration — undeclared dtypes fail with `ErrUnsupportedDType`
- TPU mixed precision (Int4) and NPU BF16 — not declared in current prototypes
- Accelerator as mandatory dependency — core builds and tests without any accelerator tag
- CGO-dependent accelerator paths — `CGO_ENABLED=0` throughout

### Core framework

- Tensor engine, autograd, neural networks, optimizers, data pipelines, CPU compute (Pure Go reference, SIMD, OpenBLAS), scheduler, memory, compiler, training, inference, quantization, interoperability, distributed execution
- Accelerator backend contract — device/capability API, tensor placement, backend registration, coverage matrix, error taxonomy, hardware-free contract tests
- Optional GPU backend — opt-in discovery, bounded transfer, device tensor, mixed precision policy, reference kernel set (add, mul, relu, sum, matmul for FP32/FP64), differential parity evidence (max abs/rel error 0)
- TPU and NPU adapter prototypes — opt-in registration, static reference descriptors, declared coverage matrices, compiler placement integration, bounded operation tests
- 1.0.0 integration — platform support matrix, CI coverage (accel-contract job on Windows/Linux AMD64/Linux ARM64), parity and benchmark evidence, API stability notes (experimental, opt-in), full test matrix verification without accelerator SDK

### Verification evidence

- All tests pass on Windows AMD64 (primary), Linux AMD64 and Linux ARM64 (compatibility) with `CGO_ENABLED=0`
- Race tests pass on Linux runners (CI)
- Cross-build matrix: 15/15 combinations pass (3 platforms × 5 tag sets)
- Module graph: `github.com/adhitiad/gotorch`, `github.com/ebitengine/purego v0.11.3`, `golang.org/x/sys v0.50.0` only; 0 cgo packages; 0 accelerator SDK dependencies
- Supply-chain check passes with recorded allowlist
- Published examples (inference, training, distributed) run on all targets

### Known limitations

- No physical accelerator hardware is required or used; all GPU/TPU/NPU paths are reference prototypes
- GPU reference kernels execute scalar math on host byte buffers; benchmarks describe byte copies, not GPU throughput
- TPU/NPU coverage remains `experimental`; no entry is `parity-verified`
- v1.0.0 is the first stable major release; see [versioning and public API compatibility](docs/public/guides/API_STABILITY.md) for compatibility guarantees

## [0.1.2] - 2026-11-30

- Added initial architecture and agent-governance documentation scaffold.
- Recorded full-framework, hybrid CPU, and first-class distributed decisions.
- Defined the engineering roadmap and platform support policy.
- Defined semantic versioning and public API compatibility rules.
- Added bounded Go fuzz targets for model parsers, tensor and message serialization, shapes, graph validation and distributed boundaries.
- Hardened untrusted model, graph and distributed message boundaries: checked wire lengths before allocation, copied decoded identifiers, rejected unknown message types and malformed graphs, bounded tensor arithmetic and corrected membership rank remapping.
- Corrected graph identity so every graph receives a non-zero stable identifier; plans and memory plans now inherit that identifier.
- Updated `github.com/ebitengine/purego` to v0.11.3.
- Added bounded stress and resource leak checks for memory pools, schedulers, in-memory transports and canceled collectives under the `stress` build tag.
- Added a reproducible benchmark collector, scheduled baseline artifacts for Windows AMD64, Linux AMD64 and Linux ARM64, and published baseline methodology and recorded results.
- Added shared native release verification for Windows AMD64, Linux AMD64 and Linux ARM64, including toolchain, formatting, test, vet, race, build and example checks.
- Added release automation that generates notes from `CHANGELOG.md`, builds command binaries for all supported targets and publishes SHA-256 checksums with a source manifest.
- Published known limitations, a version support policy and upgrade/migration notes with links from the public documentation index and release procedure.
- Completed the final architecture, dependency-license and supply-chain review: recorded the two-module allowlist with license hashes, added a repeatable supply-chain check, and documented the reviewed boundaries and residual limits.
- Synchronized the published version to `0.1.2` across source, build, documentation and CLI examples after the `v0.1.2-rc` tag.

## [0.1.2-rc] - 2026-11-30

> Retroactive reconciliation (T25.4.2): this section was added after the tag was published, during the T25.4 version audit. It was not part of the tagged commit and was never published as release notes. No GitHub Release exists for `v0.1.2-rc`. Superseded by `[0.1.2]` below on the same day; do not use.

- Release-candidate tag (annotated object `96484f9`) on commit `7119548`, whose `gotorch.Version` and `Makefile` version still said `0.1.0-alpha.1` and whose changelog contained only `Unreleased`: the tagged identity did not match its own version constants.
- Tag-triggered verification failed on Linux AMD64 and Linux ARM64 (`TestSessionConcurrentSubmit`), so the publish workflow never requested this version from the proxy; the proxy and checksum-database copies came from outside the workflow. The Git tag itself no longer exists on GitHub (removed before the immutable-tag ruleset was created on 2026-12-07); the module remains downloadable by explicit pin from the proxy.

## [0.1.0-alpha.1] - 2026-11-27

> Retroactive reconciliation (T25.4.2): this section was added after the tag was published, during the T25.4 version audit. It was not part of the tagged commit and was never published as release notes. No GitHub Release exists for `v0.1.0-alpha.1`. Superseded by `[0.1.2]`; do not use.

- First version fetched by the Go module proxy (origin commit `1157abb`). Defect: that merge commit still carried `gotorch.Version = "0.0.0-dev"`, had no `VERSION` variable in `Makefile`, contained only an `Unreleased` changelog section, and predated both release workflows, so no workflow ever ran for this tag. The Git tag no longer exists on GitHub (removed before the immutable-tag ruleset was created on 2026-12-07); the module remains downloadable by explicit pin from the proxy.
