# TASK 39 — Tensor Storage, Container & Shard Format Adapters

> **Status:** Complete — T39.0–T39.5 implemented and verified in `src/interop` (see [T39.0 audit](../audit/TASK_39_AUDIT_T39.0.md)): SafeTensors single-file and indexed-shard adapters are on-demand per-tensor reads over the TASK_32 resolver, GGUF decodes the distinct BF16 GGML type (30) to float32 reference values, NPY accepts the documented NumPy subset (format 1.0/2.0/3.0, no object/pickle dtypes), NPZ accepts bounded plain-`.npy` zip entries under an explicit override and decompression budget, and raw payloads open only through the explicit schema-1 manifest with SHA-256 verification. All seven adapters pass the TASK_38 conformance harness. No arbitrary `.bin/.ckpt/.tensor` parsing, no BF16 compute/packed target, and no graph/quantization scope was added.
> **Target branch:** main
> **Proposed release checkpoint:** v1.2.0 (provisional).
> **Priority:** P1.
> **Dependencies:** TASK_38; TASK_14; TASK_15; TASK_19; TASK_32; TASK_36.

## 1. Objective

Integrate concrete tensor-storage and model-container formats through TASK_38 without duplicating existing SafeTensors, GGUF, native-container or ONNX implementations.

A suffix is not a format contract. A new adapter requires a published specification, exact producer/version scope, limits and conformance fixtures.

## 2. Candidate format scope

| Format                  | Required treatment                                                                                                 |
| ----------------------- | ------------------------------------------------------------------------------------------------------------------ |
| SafeTensors             | Reuse current parser; qualify single-file, indexed shards, metadata and lazy/mapped lifecycle with TASK_32/TASK_15 |
| GGUF                    | Reuse current reader/registry; integrate via TASK_38; GGUF K-quant extension remains in TASK_36                    |
| GoTorch native artifact | Reuse/version the native container; define schema and migration behavior                                           |
| NPY / NPZ               | Add a documented NumPy subset with bounded headers, dtype, shape, endian and archive limits                        |
| Raw tensor payload      | Accept only with explicit versioned manifest for dtype, shape, byte order, layout, offset, length and checksum     |
| .bin / .ckpt / .tensor  | Treat as ambiguous suffixes. Require known producer/specification and validated content                            |

ONNX protobuf and external tensor data remain graph/model exchange concerns owned by TASK_42, with existing behavior governed by TASK_11.

## 3. Work breakdown

### T39.0 — Format inventory and selection

- [x] Map existing parsers, registries, manifest schemas, shard indexes and mapped-storage paths. (Evidence: [T39.0 audit](../audit/TASK_39_AUDIT_T39.0.md) §1.)
- [x] Select exact specifications and versions for new adapters; document why each is needed. (Evidence: audit §2 — NumPy NPY 1.0/2.0/3.0 subset and NPZ container subset pinned from `numpy.lib.format`; GGUF BF16 enum 30 pinned from upstream ggml `ggml_type`; raw-manifest schema v1 defined locally because no external specification exists.)
- [x] Identify overlap with TASK_32 SafeTensors, TASK_36 GGUF K-quants and TASK_11 ONNX. (Evidence: audit §3.)

**Acceptance:** every selected adapter has a named specification, pinned fixtures, license review and non-overlapping ownership. (Evidence: audit §§2–4 — hand-built specification-shaped fixtures only; no third-party code or data copied.)

### T39.1 — Common storage adapter integration

- [x] Integrate existing SafeTensors, GGUF and GoTorch-native paths with TASK_38 contracts. (Evidence: thin adapters from TASK_38 retained; SafeTensors adapter extended in place.)
- [x] Preserve parser limits and diagnostics. (Evidence: adapter `Limits()` remain contract∩parser intersections; parser errors still map through `artifactAdapterParserError`/`ResourceLimitError`.)
- [x] Define single-file, multi-file and indexed-shard resolution with deterministic ordering and duplicate rejection. (Evidence: directory and `safetensors.index.json` locators delegate to `ResolveCheckpointIndex` in `artifact_safetensors_sharded.go`; detection recognizes exactly one directory layout in `artifact_detect.go`. Tests: `TestSafetensorsArtifactAdapterShardedDirectoryLifecycle`, `TestSafetensorsArtifactAdapterShardedRejections`.)
- [x] Preserve tensor metadata and aliases without unnecessary materialization. (Evidence: header-only inspection for single-file and sharded SafeTensors; canonical alias/overlap semantics unchanged; raw-manifest alias groups reuse `CanonicalTensorManifest` validation.)
- [x] Extend GGUF tensor decoding to BF16 as a distinct GGML type (pinned upstream ggml enumeration and block layout): register the type, decode BF16 bits to Float32 reference values with golden fixtures covering NaN/Inf/signed zero, and keep it separate from F16. This is storage decoding only; it does not add BF16 as a model compute target and does not absorb TASK_36 K-quant work. (Evidence: `GGMLTypeBF16 = 30` in `ggml.go`; canonical dtype `bfloat16`/raw in `artifact_gguf_adapter.go`. Tests: `TestGGMLBF16GoldenDecode`, `TestGGMLBF16RegistryLayout`, `TestGGUFBF16FileAndAdapter`, inference `TestGGUFLoadBF16ReferenceForward` proves dense-only binding under opt-in packed mode.)

**Acceptance:** current format regression tests and common adapter conformance pass. (Evidence: `TestArtifactAdapterConformance` now covers SafeTensors/GGUF/Native/ONNX/NPY/NPZ/RawManifest through the registry harness; full `go test ./...` green.)

### T39.2 — NPY / NPZ tensor adapters

- [x] Implement only explicitly selected NPY versions, dtypes, byte orders, ranks and shape semantics. (Evidence: `src/interop/npy.go` + `npy_dict.go` — majors 1..3 minor 0, strict literal header tokenizer, documented descr subset, checked numel/payload arithmetic; Fortran order reordered to logical values by `decodeTypedPayload` in `tensor_decode.go`.)
- [x] Add bounded NPZ extraction with path-traversal rejection, compressed/uncompressed size limits, entry limits and decompression budgets. (Evidence: `artifact_npz_adapter.go` — plain `.npy` entry names only, Store/Deflate only, entry-count and summed-decompressed budgets enforced before payload reads, CRC verified by the zip reader on full reads.)
- [x] Reject object/pickle arrays and unsupported dtype descriptors. (Evidence: descr kinds `O`/`V`/`S`/`U`/`M`/`m` and all unlisted kinds/widths rejected in `parseNPYDescr`. Tests: `TestNPYRejections`, `TestNPZRejections`.)
- [x] Map arrays into canonical tensor metadata without silent dtype conversion. (Evidence: canonical dtype token is the payload dtype; `ReadTensor` returns that exact dtype. Tests: `TestNPYHeaderParseAndDecodeDtypes`, `TestNPYAdapterInspectOpenReadAndLifecycle`.)

**Acceptance:** pinned NumPy fixtures match shape, dtype, byte order and values; malformed archives fail safely. (Evidence: hand-built specification-shaped fixtures for little/big endian, scalar, empty, bool, Fortran order, and versions 1/2/3; `FuzzNPYHeaderDecode` ran 20s clean in the implementation session.)

### T39.3 — Explicit raw-tensor manifest adapter

- [x] Define versioned raw-tensor schema including offsets, alignment, layout, endianness, checksums and shard identity. (Evidence: `RawTensorManifest` schema 1 in `artifact_raw_manifest.go`, mapped one-to-one onto `CanonicalTensorManifest`; no second registry schema.)
- [x] Validate offset/length overflow and file-range containment before mapping or reading. (Evidence: canonical range/overflow/overlap validation plus dtype-alignment rule in `buildCanonical`; payload containment including symlink resolution in `resolveContainedPayload`, following the TASK_15 `ShardManifest` pattern.)
- [x] Reuse TASK_15 mapped-storage handles where safe. (Evidence: payloads are held through `storage.OpenReadOnlyStorage` (mmap with portable ReadAt fallback) and copied into owned tensors, so no borrowed tensor outlives the handle. Files: `artifact_raw_adapter.go`, `artifact_raw_handle.go`.)
- [x] Require explicit manifest; never infer dimensions or dtype from .tensor or .bin suffix. (Evidence: registry detection requires the `raw-manifest` override and the adapter parses only the manifest JSON. Test: payload `.bin` pointed at the raw adapter is rejected in `TestRawManifestValidationRejections`.)

**Acceptance:** deterministic round-trip and adversarial offset/length tests pass on supported platforms. (Evidence: `MarshalRawTensorManifest`/`ParseRawTensorManifest` round-trip in fixtures; `TestRawManifestValidationRejections` covers unknown fields, schema version, out-of-range offset, unaligned offset, overlap vs identical alias, unknown dtype; `FuzzRawTensorManifest` ran 15s clean.)

### T39.4 — Large-model and shard lifecycle

- [x] Add bounded lazy reads and deterministic multi-shard loading. (Evidence: SafeTensors handle retains shard files and reads one tensor range per `ReadTensor`; NPZ/NPY/raw reads are per-tensor; ordering is name-sorted everywhere canonical manifests are emitted. Tests: sharded lifecycle + conformance cycles.)
- [x] Test concurrent reads, cancellation, close/reopen, handle accounting and partial-shard rollback. (Evidence: conformance harness concurrent reads/cancellation/close cycles for all seven adapters; sharded test concurrent reads across both shards and repeated open/close; raw `Open` rolls back already-opened storage handles on any payload failure (`TestRawManifestIntegrityRejections`); SafeTensors `Open` closes already-opened shard files on failure.)
- [x] Verify integrity before publishing a model revision to TASK_19. (Evidence: raw `Open` verifies full-file SHA-256 for every payload before issuing a handle and per-tensor SHA-256 before publishing a tensor; NPZ verifies CRC on full entry reads; SafeTensors has no digest in-format, so its guarantee remains structural — stated in MODEL_INTEROP. Adapters publish nothing into the TASK_19 registry themselves.)
- [x] Keep memory accounting/residency consistent with TASK_15. (Evidence: every read allocates at most one validated tensor payload (bounded by contract element/byte budgets checked before allocation); raw payload residency goes through TASK_15 storage handles released exactly once at handle close; returned tensors are owned copies outside those handles.)

**Acceptance:** repeated load/close and failed loads leave no leaked handles, stale indexes or partially published model state. (Evidence: conformance + lifecycle tests above; `go test -race` clean for `src/interop` and `src/inference` in the implementation session, with Linux race CI remaining the native source of truth.)

### T39.5 — Adapter compatibility documentation

- [x] Publish a matrix of format version, producer, dtype, tensor semantics, sharding, memory mode and platform. (Evidence: TASK_39 matrix table in `docs/public/guides/MODEL_INTEROP.md`.)
- [x] Document ambiguous suffixes and conversion routes. (Evidence: MODEL_INTEROP TASK_39 non-claims; KNOWN_LIMITATIONS NPY/NPZ/raw bullet; ADR-0021 TASK_39 addendum.)
- [x] Extend CLI only where it fits TASK_10's existing inspection/validation/conversion contracts. (Evidence: no CLI change — no existing CLI contract consumes the artifact registry (verified by search over `cmd/`), so extending it would invent a new surface; recorded as an explicit decision in the T39.0 audit §4 and MODEL_INTEROP.)

**Acceptance:** documentation matches parser behavior and formats are versioned separately. (Evidence: MODEL_INTEROP/KNOWN_LIMITATIONS/usage pages/ADR updated in the same change; `pwsh -NoProfile -File .github/scripts/validate-docs.ps1` run in the implementation session.)

## 4. Non-goals

- Arbitrary .bin, .ckpt or .tensor parsing without producer specification.
- Rewriting SafeTensors or GGUF readers.
- Graph execution/operator conversion (TASK_42).
- Legacy Python pickle loading (TASK_40).
- Quantization kernel implementation (TASK_41).

## 5. Definition of Done

- [x] Selected adapters implement TASK_38 and pass conformance. (Evidence: `TestArtifactAdapterConformance` covers all seven built-in adapters.)
- [x] SafeTensors/GGUF/native regressions remain green. (Evidence: full `go test ./...`, cross-builds for Windows AMD64/Linux AMD64/Linux ARM64, and race subsets pass in the implementation session; native CI on push remains the source of truth.)
- [x] NPY/NPZ and raw tensor scope is explicit, bounded and pinned. (Evidence: T39.0 audit; subset constants and budgets in `npy.go`/`artifact_npz_adapter.go`/`artifact_raw_manifest.go`.)
- [x] Mapped-storage and multi-shard lifecycles pass resource/race tests. (Evidence: lifecycle/conformance suites above plus local `-race` runs; Linux CI race gate applies on push.)
- [x] Compatibility and migration docs are published. (Evidence: MODEL_INTEROP TASK_39 section, KNOWN_LIMITATIONS, ADR-0021 addendum, usage pages.)
