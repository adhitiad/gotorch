# TASK_38 Audit — T38.0 Existing Artifact and Loader Audit

> **Audit date:** 2026-12-10
> **Repository:** `adhitiad/gotorch`
> **Audited HEAD:** `de2e939` (branch `main`, clean tree at audit start)
> **Stable package baseline:** `v0.2.7`; repository marker `VERSION=1.0.1-dev` is not a published release and is not changed by this audit.
> **Status:** T38.0 inventory complete. This report distinguishes parser/read support from model assembly and execution; it claims no new format support.

## 1. Executive result

GoTorch already has bounded parsers and separate runtime paths for SafeTensors, GGUF, the native container, and ONNX, plus three different manifest vocabularies and two different format vocabularies. The gap T38.1–T38.3 must close is the absence of one shared, content-first contract for artifact identity, adapter lifecycle/capability reporting, and canonical tensor metadata — not the absence of parsers.

**Decision:** place the shared contract additively in `src/interop` (the package that already owns the format/dtype/operator matrices and the bounded parsers), reuse every existing parser and limit type, and register exactly one built-in adapter in this change (SafeTensors) as the first contract consumer. Do not create a second model registry, a second SafeTensors/GGUF reader, or a parallel tensor-metadata type that silently replaces the existing ones; the canonical types must map explicitly between the existing vocabularies.

## 2. Source inventory by concern

### 2.1 Format identity today (three live vocabularies)

| Vocabulary | Location | Values | Boundary |
|---|---|---|---|
| `interop.Format` | `src/interop/compatibility.go:19-24` | `onnx`, `safetensors`, `native`, `huggingface` | Compatibility/dtype/operator matrices only; **no `gguf`** |
| `inference.ModelFormat` | `src/inference/model_artifact.go:26-39` | `gguf`, `onnx`, `safetensors`, `native` (+ unknown) | Runtime artifact discriminator for TASK_14; **no `huggingface`** |
| Free-form strings | `src/registry/model_manifest.go` (tensor-file `Format`, schema dtype/layout), `src/hub`, polyglot test fixtures | producer-defined tokens | Registry lifecycle metadata; not a closed format enum |

No existing type records artifact *kind* (storage vs graph vs checkpoint vs quantization encoding vs associated assets). `interop.Format` mixes a container (safetensors), a graph format (onnx), a container (native), and a composite metadata source (huggingface) in one enum.

### 2.2 Container parsers and their ownership/lifecycle

| Format | Parser entry points | Ownership / loading mode | Default bounds (verified) |
|---|---|---|---|
| SafeTensors | `ReadSafetensorsFile`, `ParseSafetensors`, `ReadSafetensorsNames`, `ParseSafetensorsIndex`/`ReadSafetensorsIndexFile`, `LoadSafetensorsWeights` (`src/interop/safetensors*.go`) | Whole file read into memory (`io.ReadAll` + payload copy in `ParseSafetensors`); header-only name scan exists (`ReadSafetensorsNames`) and is already used to rebuild an index in `LoadModelBundle` (`model_export.go`). Eager copy, not mmap/streaming | 1 GiB/file, 1 MiB header, 4096 tensors, rank 8, 2^26 elements/tensor (`safetensors.go:30-39`); loader: 4 GiB total (`safetensors_loader.go:29-39`) |
| GGUF | `ParseGGUF`/`ParseGGUFFile` (`src/interop/gguf.go:186,338`); runtime assembly in `src/inference/gguf_model.go` | Parser is metadata-only over a caller `io.ReaderAt` source; payloads read on demand. The only genuinely lazy/mapped path today | 1 GiB file, 10000 tensors, 2^31 elements/tensor (parser metadata only; materialization is budget-gated by the loader) (`gguf.go:36-47`); versions 2–3 only |
| Native (`GOTMODEL`) | `MarshalNative`/`ParseNative`/`ReadNativeFile` (`src/interop/native.go:106,152,223`) | Whole file read; header+payload SHA-256 verified; payload copied out on `Payload()` | 1 GiB file/header/payload, version 1 only (`native.go:20-25,59-67`) |
| ONNX | `ImportONNX`, `ParseONNX`, `ParseONNXWithBaseDir` (`src/interop/onnx.go:184,210,219`) | Whole message read into memory; initializers materialized as tensors; external data rejected unless explicitly allowed + bounded + confined to base dir | 256 MiB file, 10000 nodes, IR 7–10, opset 7–22 (`onnx.go:16-70`) |

All four treat files as untrusted: counts, ranks, string lengths, offsets, and overflow are checked before allocation, and unknown fields/versions are rejected. None of them is selected by content sniffing; the caller chooses the parser (or the file name) explicitly.

### 2.3 Tensor metadata types (four shapes of the same idea)

- `interop.SafetensorsTensor` — name + resolved `dtype.DType` + `shape.Shape`; byte offsets are private to `SafetensorsFile`.
- `interop.GGUFTensorInfo` — name, raw GGUF dimensions (fastest axis first), `GGMLType`, offset/absolute offset, elements, byte size (`gguf.go:152-160`).
- `inference.TensorInfo` — name, producer dtype string (e.g. `Q4_0`), dimensions, byte size, offset, alignment, quant type string (`model_artifact.go:134-166`). Its `Validate` checks only non-empty name/dtype and non-negative size/offset.
- `registry.ManifestTensorSchema` (schema v2) — name, shape, producer dtype, layout token (`model_manifest.go:170-175`); declaration only, no byte ranges.

None carries byte-order, storage encoding, per-tensor quantization metadata, or tied/alias identity. That missing alias/byte-range layer is exactly T38.3's scope; the canonical type must be convertible from each of the four without changing their semantics.

### 2.4 Manifests and registries already in the tree

| Type | Location | Scope (must not be conflated) |
|---|---|---|
| `ModelCompatibilityManifest` v2 | `src/interop/manifest.go` | Declares per-architecture parity evidence against the matrices; executes nothing |
| `ModelLoadManifest` + `ReadModelBundlePlan`/`LoadModelBundle` | `src/interop/model_build.go`, `model_export.go` | Concrete bundle just built/loaded: revision, tokenizer assets, shards, dtypes, optional LoRA adapter |
| `registry.ModelManifest` schema v2 | `src/registry/model_manifest.go` | TASK_19 lifecycle identity: immutable revision, tensor files with digest/size/format/role, architecture, tokenizer, quantization declarations, source/license/provenance; store/resolve/verify in `src/registry` |
| `storage.ShardManifest` | `src/storage/shard_manifest.go` | Split-model shard list validated against a base dir incl. symlink-escape and optional SHA-256 at open time |
| `SafetensorsIndex` | `src/interop/safetensors_index.go` | `weight_map` name→shard only, plus optional `total_size` |

Duplicate-responsibility risks found: (a) three format vocabularies in §2.1; (b) five manifest shapes that all mention files/digests/revision in different vocabularies; (c) `LoadModelBundle` rebuilds a SafeTensors index by marshaling a Go map (`model_export.go:366-389`), which silently lets a duplicate tensor name in a later shard overwrite an earlier one — any generalized index builder must detect duplicates instead; (d) `inference.ModelArtifact` duplicates descriptor concepts also present in `transformer` architecture descriptors and HF plans.

### 2.5 Assembly and execution are separate paths today

- HF SafeTensors: `BuildAndLoadDecoderOnlyModel` (`model_build.go:228`) requires a pre-built `*SafetensorsIndex`; test coverage is synthetic only (see TASK_32 audit). Assembly ≠ tokenizer binding: the builder does not load a tokenizer.
- GGUF: `GGUFModelLoader` (`src/inference/gguf_model.go`) assembles, binds its own tokenizer (`gguf_tokenizer.go`), and executes; this is the TASK_30-qualified path for one pinned Qwen2.5 Q4_0 file.
- ONNX: graph import/validate plus a closed-operator executor in `src/interop`/`src/inference`; a parsed graph is not blanket executable support.
- Quantization: GGML block types are *inside* GGUF (parser registry in `src/interop/ggml.go`, packed execution in `src/inference/gguf_packed.go`); ONNX QDQ/QOperator semantics are preserved separately; GPTQ exists only as an isolated dequantizer (`src/interop/gptq.go:20`). Quantization is an encoding nested in a container, never a filename.

### 2.6 Mapped/lazy storage and budgets

`src/storage` provides heap/lazy materialization (`lazy.go`), mmap-backed storage (Windows/Linux implementations), residency accounting, and the shard-manifest validator above. Only the GGUF path consumes `io.ReaderAt`-style sources today; SafeTensors/native/ONNX parsers copy whole files. Any adapter capability reporting must therefore declare its real loading mode (eager copy vs on-demand) instead of claiming lazy/off-heap generically.

## 3. Mapping of related workstreams and public claims to source/tests

- **TASK_14** (in progress): bounded GGUF/ONNX/SafeTensors subsets above; complete GPTQ/AWQ/EXL2 assembly explicitly unsupported. Evidence: parser tests in `src/interop` (`gguf_test.go`, `onnx_test.go`, `safetensors*_test.go`) and `model_build_test.go`.
- **TASK_19** (complete): `src/registry` manifest schema v2 + store/resolve/verify. T38.3 reuses its identity/integrity semantics (immutable revision, digest forms, source/license/provenance fields); it does not create a second registry.
- **TASK_24** (complete): polyglot responsibility/negotiation contracts (`src/polyglot`, `ContractVersion=1`) and the repo's instance-based registry pattern (`data.SchemaRegistry`: validate-before-lock, duplicate rejection, clone-in/clone-out, sorted names). T38.2 follows that pattern; no global mutable registry.
- **TASK_32** (T32.0 complete): HF builder trace and the pinned SmolLM2 target. T32.1 consumes this contract; it must not invent a SafeTensors-only abstraction.
- **TASK_36** (planned): K-quant extension selects one format later against `src/inference/gguf_packed.go`; T38 only reserves the nested-quantization slot in the manifest, it implements no K-quant decoding.
- **Public claims:** `docs/public/guides/MODEL_INTEROP.md` is the executable matrix sourced from `src/interop` registries; HF decoder rows stay `experimental` with synthetic parity only. Nothing in T38.0 changes any public support status.

## 4. Reuse decisions (no public semantics changed)

1. Canonical format IDs are the existing strings (`safetensors`, `gguf`, `native`, `onnx`) so `interop.Format` and `inference.ModelFormat` map onto them by table, not by new invention; `huggingface` remains a composite-asset source handled at model-manifest level, not a single-file container.
2. Detection reuses the existing validated header decoders (`decodeSafetensorsHeader`, GGUF magic/version bytes, native magic/version) and never trusts a filename; ONNX has no magic, so it is detected only by explicit override pending a bounded parse, and any override contradicting strong content evidence is an ambiguity error.
3. The SafeTensors adapter reuses `ReadSafetensorsNames`/`ReadSafetensorsFile` and reports eager-copy loading honestly; model assemblability/executability stay `false` at adapter level — assembly remains the HF builder's and GGUF loader's separate capability.
4. Adapter registration follows the `data.SchemaRegistry` pattern: instance registry, validate before lock, atomic duplicate/overlap rejection, clones/defensive copies, deterministic sorted output. Overlapping version ranges for one format are rejected at registration (fail-fast deterministic resolution) rather than resolved by hidden priority.
5. Manifest validation reuses existing digest form (`sha256:<64 lowercase hex>`, as in `ModelLoadManifest.Checksums`), plain-basename shard rules (`validateShardFileName`), and bounded-string discipline; errors never echo file contents or credentials (provenance URLs with userinfo are rejected).

## 5. Verification record

- **Performed:** source inventory of `src/interop` (compatibility, dtype matrix, SafeTensors/GGUF/native/ONNX parsers, manifests, limits), `src/inference` artifact/GGUF runtime, `src/registry` manifest schema, `src/storage` lazy/mmap/shard validation, `src/transformer` architecture/parameter-name registries, and `src/data` tokenizer/registry patterns; diff audit-baseline→HEAD for parser packages; mapping of TASK_14/19/24/32/36 headers and the public matrix to source.
- **Not performed:** running the test suites (inventory is static; behavior is verified by the T38.1–T38.3 tests added with the contract), downloading any checkpoint, or changing any parser.
- **Conclusion:** T38.0 is complete as an inventory. The smallest correct next slice is the additive contract in `src/interop` with one SafeTensors adapter; GGUF/ONNX/native adapter migration remains T38.5 work and must not be claimed here.
