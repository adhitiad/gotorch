# TASK_39 Audit — T39.0 Format Inventory and Selection

> **Date:** 2026-12-12 (implementation session for T39.0–T39.5).
> **Scope:** inventory of existing parsers/registries/manifests/shard
> indexes/mapped-storage paths, exact specification selection for new
> adapters, overlap analysis, fixture and license provenance. This
> audit is the T39.0 acceptance record; implementation evidence for
> T39.1–T39.5 is recorded in `TASK_39.md` checkboxes and MODEL_INTEROP.

## 1. Existing inventory (source-backed, HEAD before TASK_39 edits)

| Area | Existing code | State before TASK_39 |
|---|---|---|
| Artifact contract | `src/interop/artifact_contract.go`, `artifact_detect.go`, `artifact_manifest.go`, `artifact_tensor_manifest.go`, `artifact_adapter.go`, `artifact_status.go` (TASK_38 complete) | Closed format list `safetensors/gguf/native/onnx`; content-first detection; per-adapter budgets; conformance harness `runArtifactAdapterConformance` |
| SafeTensors parser | `safetensors.go`, `safetensors_reader.go` (+`_part2`), `safetensors_codec.go`, `safetensors_writer.go`, `safetensors_index.go`, `safetensors_loader.go` | Bounded header/offset validation; eager whole-file read; indexed-shard loader |
| SafeTensors checkpoint resolution | `hf_checkpoint.go` `ResolveCheckpointIndex` (TASK_32) | Index-authoritative sharded layout and header-built single-file layout; duplicate/ambiguous rejection; canonical conversion — **not** exposed through the TASK_38 locator (single file only) |
| GGUF parser/registry | `gguf.go`, `gguf_part2.go`, `gguf_part3.go`, `gguf_storage.go`, `ggml.go`, `ggml_q6k.go` | Decodable: F32, F16, Q4_0, Q4_1, Q5_0, Q5_1, Q8_0, Q8_1, Q6_K (TASK_36). Size-only: Q2_K, Q3_K, Q4_K, Q5_K, Q8_K. **No BF16** (unknown enum rejected whole-file) |
| Native container | `native.go`, `native_header.go`, `native_helpers.go` | Versioned container; digest-verified; StateDict/checkpoint payloads only through the TASK_38 adapter |
| ONNX | `onnx*.go`, `artifact_onnx_adapter.go` | Embedded-graph only in the adapter; external data rejected at construction. Graph exchange stays TASK_42/TASK_11 |
| Mapped/file storage | `src/storage/mmap_*.go`, `file_storage.go` (`OpenFileReadOnly`, `OpenReadOnly`, `OpenReadOnlyStorage`), `lazy.go`, `residency.go`, `shard_manifest.go` (TASK_15 complete) | Retain/release storage handles; `ShardManifest.Validate` does symlink-contained shard resolution + optional SHA-256 (pattern reused by the raw adapter) |
| Model registry integrity | `src/registry` (TASK_19 complete) | Immutable revisions/digests; TASK_39 adapters publish nothing there (integrity-before-publish is verified at adapter `Open`, registry binding stays the caller's TASK_19 step) |
| NPY/NPZ | — | **Absent.** No parser, no format ID, no fixtures |
| Raw tensor payload | — | **Absent.** No manifest schema; `.bin`/`.tensor` suffixes ambiguous by design |

## 2. Selected specifications (pinned)

### 2.1 NPY format versions 1.0, 2.0, 3.0 — SELECTED (subset)

- Specification: NumPy `numpy.lib.format` documentation,
  <https://numpy.org/doc/stable/reference/generated/numpy.lib.format.html>
  (retrieved 2026-12-12). Magic `\x93NUMPY`; major/minor version bytes;
  HEADER_LEN uint16 LE (v1) or uint32 LE (v2+); header is a Python
  literal dict terminated by `\n` and space-padded to 64-byte alignment;
  v3 header is UTF-8 (v1/v2 ASCII/latin1 in practice).
- Accepted subset (explicit, in `src/interop/npy.go`): majors 1..3 with
  minor 0; exactly the keys `descr`, `fortran_order`, `shape` parsed by
  a strict literal tokenizer (no Python evaluation); descr kinds
  `b1`, `i`/`l`/`q`/`u`/`L`/`Q` at supported widths, `f2/f4/f8`,
  `c8/c16`; byte orders `<`, `>`, `|` (1-byte kinds only), `=`/absent
  (little-endian on every supported platform: Windows/Linux AMD64 and
  Linux ARM64 are little-endian). Fortran-order payloads are reordered
  to logical C-order values; dtypes are never converted.
- Rejected explicitly: kind `O` (object/pickle arrays), `V`
  (structured/void), `S`/`U` (strings), `M`/`m` (datetime), unknown
  kinds/widths, malformed/duplicate/foreign header keys, non-literal
  header expressions.
- Why needed: NPY is the canonical single-array interchange for dataset/
  embedding exchange; NPZ is its multi-array zip container. No existing
  GoTorch path reads either.
- Fixtures: hand-built writer-shaped bytes in
  `src/interop/artifact_npy_test.go` (`buildNPYBytes`), generated from
  the specification text above — no third-party binary fixtures, no
  copied NumPy code or data. License review: the format specification
  text was read for interoperability (facts of the format); all parser
  code and fixtures are original GoTorch code. No NumPy source was
  ported.

### 2.2 NPZ container (zip of `.npy` entries) — SELECTED (subset)

- Basis: NumPy NPZ definition in the same specification (a zip file
  containing one `.npy` file per array). GoTorch container contract
  version is `1` because the zip container itself carries no version
  field; each entry keeps its own NPY format version.
- Accepted subset: Store/Deflate entries only; entry names must be
  plain `.npy` basenames (no directories, separators, traversal, or
  duplicates); any non-`.npy` entry rejects the archive. Entry count
  bounded by contract `MaxTensors`; compressed size by
  `MaxTotalBytes`; summed uncompressed size by the mandatory positive
  `MaxDecompressedBytes` budget; zip CRC verified on full entry reads.
- Detection honesty: a generic zip header is **not** proof of NPZ (it
  may be a PyTorch checkpoint), so registry detection requires an
  explicit `npz` override — the adapter then proves the contents.
  Without an override, zip input stays an ambiguous diagnostic.

### 2.3 GGUF BF16 tensor type — SELECTED (storage decoding only)

- Pinned enumeration: upstream `ggml` `enum ggml_type` in
  `include/ggml.h` (ggml-org/ggml, retrieved 2026-12-12):
  `GGML_TYPE_BF16 = 30`, next to `F32=0`, `F16=1`, the existing
  K-quant assignments 10..15 already used by GoTorch, and
  `GGML_TYPE_F64=28`/`IQ1_M=29` neighbours. Block layout is the
  upstream raw 2-byte element (1 element / 2 bytes per block), and
  upstream conversion is `(uint32)bits << 16` — restated from that
  observation, not copied code.
- Scope boundary: registered as a distinct decodable GGML type in
  `src/interop/ggml.go` (raw canonical tensor, never `ggml-block`),
  golden-tested for NaN payloads, ±Inf, ±0, subnormals (`TestGGMLBF16GoldenDecode`).
  Inference-level evidence (`TestGGUFLoadBF16ReferenceForward`) proves
  the dense float32 reference path and that opt-in packed mode still
  binds dense. No BF16 packed/compute target is claimed; K-quant
  formats remain TASK_36/TASK_41.

### 2.4 Raw tensor manifest schema v1 — DEFINED (GoTorch-owned)

No external raw-tensor manifest specification exists to pin, which is
precisely why suffix-based inference is prohibited. TASK_39 therefore
defines schema `1` locally (`gotorch-raw-tensor`): explicit files
(plain basenames, size, SHA-256), tensors (canonical dtype token,
shape, `contiguous` layout, explicit byte order, aligned offset,
exact byte size, per-tensor SHA-256, optional alias group), strict
JSON, sorted unique names. The parsed form maps one-to-one onto
`CanonicalTensorManifest` (TASK_38) instead of creating a second
registry schema; payload path containment reuses the TASK_15
`ShardManifest` symlink rules, and payload access reuses TASK_15
storage handles (`storage.OpenReadOnlyStorage`). Fixtures are
generated in-test (`writeRawManifestFixture`); no producer format is
claimed beyond this schema.

## 3. Overlap / ownership analysis

| Adjacent workstream | TASK_39 boundary |
|---|---|
| TASK_32 SafeTensors assembly | Reused, not duplicated: sharded artifact resolution delegates to `ResolveCheckpointIndex`; the HF builder/loader path is unchanged |
| TASK_36 GGUF K-quants | Untouched: BF16 is a raw GGML type, separate from Q6_K/Q4_K decoders and packed kernels |
| TASK_11 / TASK_42 ONNX | Untouched: ONNX stays graph scope; its adapter stays embedded-only |
| TASK_15 mapped storage | Reused for raw payloads (TASK_15 storage handles); SafeTensors/GGUF keep their existing retained-file handles, and no borrowed tensor ever outlives its handle |
| TASK_19 registry | No second registry: adapters verify integrity at `Open`; binding an immutable TASK_19 revision remains the caller's existing step |
| TASK_40 pickle conversion | Untouched and still prohibited in core; NPY object arrays are rejected rather than converted |
| TASK_41 quantized artifacts | Untouched: no quantization kernel or GPTQ/AWQ/EXL2 decoding added |

## 4. Selection decision

GO for exactly the four items above (SafeTensors sharded/lazy
qualification reusing TASK_32, GGUF BF16 storage decoding, NPY subset,
NPZ subset, raw-manifest schema v1). NO-GO, explicitly deferred or
rejected: arbitrary `.bin`/`.ckpt`/`.tensor` parsing, NPY
object/structured/string/datetime dtypes, NPZ entries beyond plain
`.npy` files, split/multi-file GGUF containers, mmap-backed borrowed
SafeTensors tensors, and any CLI surface (no existing CLI contract
consumes the artifact registry, so T39.5 adds none).
