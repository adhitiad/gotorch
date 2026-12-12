# ADR-0021: Universal model artifact contract and adapter registry

- Status: Accepted
- Date: 2026-12-10

## Context

GoTorch already has bounded parsers for SafeTensors, GGUF, the native
container, and ONNX, but each path grew its own format vocabulary,
tensor-metadata shape, manifest shape, and lifecycle rules. Two format
vocabularies are live today (`interop.Format` without GGUF, and
`inference.ModelFormat` without Hugging Face), and adding every new
extension or quantization scheme as an unrelated loader would duplicate
parsers, lifecycles, and support claims.

Any model file, manifest, or graph is untrusted input. Identity must
therefore come from validated content structure, never from a filename
extension, and readability of a container must never be reported as
model assemblability or executability.

## Decision

Adopt one additive contract in `src/interop`, versioned by
`ArtifactSchemaVersion = 1`:

- **Taxonomy and format identity.** `ArtifactKind` classifies storage,
  graph, checkpoint, quantization-encoding, and associated-assets roles.
  `ArtifactFormatID` uses the strings already used by the existing
  vocabularies (`safetensors`, `gguf`, `native`, `onnx`) with a numeric
  version range per format. A quantization scheme is a nested encoding
  inside a storage or graph container, never a filename.
- **Content-first detection.** `DetectArtifactHeader` /
  `DetectArtifactFile` classify only validated header structure (GGUF
  and native magic/version, SafeTensors header JSON). Filenames are
  ignored entirely. ONNX has no magic, so it is only *declared* via an
  explicit override (evidence `override`) pending a bounded parse; an
  override contradicting strong content evidence is an ambiguity error.
  Zip-based checkpoint containers are always ambiguous diagnostics:
  arbitrary pickle deserialization remains prohibited in the Go core.
- **Manifests.** `ArtifactManifest` declares identity, kind, format and
  producer version, revision, member files with sizes and optional
  SHA-256 digests, architecture/tokenizer references, optional nested
  quantization, license, and provenance. `CanonicalTensorManifest`
  adds config/generation/adapter/external-data references and canonical
  tensor metadata: name, shape, dtype token, layout/strides, byte
  order, storage encoding, source file, absolute byte range, tied/alias
  identity, and optional per-tensor quantization. Both parse strictly
  (unknown fields and duplicate JSON keys rejected), marshal
  deterministically, and reject overflow, duplicate names, out-of-file
  ranges, overlapping non-alias ranges, and conflicting aliases.
- **Adapter lifecycle and capabilities.** `ArtifactAdapter` exposes
  inspect/open with context cancellation at safe boundaries,
  `Format`/`Kind`/`VersionRange`, and separately reported
  `ArtifactCapabilities` (artifact-readable, tensor-readable,
  model-assemblable, executable, trainable, plus an honest loading
  mode). Storage handles read tensors; graph handles read graphs; a
  handle is never published on partial failure.
- **Deterministic registration.** `ArtifactAdapterRegistry` is an
  instance registry in the existing `data.SchemaRegistry` pattern:
  validate before lock, atomic rejection of duplicate or overlapping
  version ranges, defensive copies, sorted listings. Registration
  overlap is rejected fail-fast instead of being resolved by hidden
  priority. No global mutable registry is introduced.
- **Built-in adapters.** `NewDefaultArtifactAdapterRegistry`
  registers four thin adapters over the existing parsers:
  SafeTensors (eager; header inspection, owned tensor copies),
  GGUF (on-demand; canonical manifests and dequantized-float32 reads
  for decodable GGML types), native (eager; digest-verified container
  with StateDict/checkpoint tensor reads), and ONNX (eager; validated
  graph returned as an owned re-import per `ReadGraph` call, embedded
  data only). Each reports
  assemblable/executable/trainable as false at adapter level; assembly
  and execution remain the separate builder/executor paths. The
  original first slice was SafeTensors alone; GGUF, native, and ONNX
  migrated incrementally under TASK_38 T38.5 without changing their
  parsers.
- **Adapter status and conformance.** `ArtifactAdapterRegistry.Statuses`
  returns one normalized `ArtifactAdapterStatus` per registered
  adapter/version range, reusing the compatibility matrix's
  `SupportStatus` values and carrying local evidence references.
  Descriptors declared by an adapter are normalized against the
  adapter's own format/kind/version/capabilities/limits, so a status
  cannot overstate the registered adapter. Reusable conformance runs
  through `InspectArtifact`/`OpenArtifact` cover lifecycle, malformed
  input, cancellation, repeated open/read/close cycles, concurrent
  reads, and use-after-close.

Version rules follow ADR-0017/ADR-0009: schema version 1 is the only
accepted version; additive optional fields may be added within a
version only when old readers can ignore them safely, otherwise the
version must bump with an explicit migration path. Unknown fields are
never silently dropped.

## Alternatives

- A new `src/artifact` package with its own registry: rejected. It
  would create a third format vocabulary and a second model registry
  next to `src/registry`, which TASK_38 explicitly forbids.
- Extension-based detection: rejected. Extensions are spoofable hints,
  and trained checkpoints reuse `.bin`, `.ckpt`, and `.pt` ambiguously
  across producers.
- Fixing format identity inside `interop.Format` by adding GGUF:
  deferred. `Format` drives the published compatibility/dtype matrices;
  changing its closed set is a separate compatibility decision. The
  contract instead maps both existing vocabularies explicitly.
- Priority-based adapter selection for overlapping versions: rejected
  in favor of fail-fast registration rejection, which is deterministic
  and auditable.

## Consequences

- SafeTensors, GGUF, native, and ONNX files can be inspected through
  one registry without filename trust. SafeTensors inspection remains
  header-only, GGUF inspection parses GGUF metadata/descriptors, native
  inspection verifies container digests without decoding the payload,
  and ONNX inspection performs the importer's full bounded parse
  because no header-only ONNX path exists. ONNX still requires an
  explicit override for registry selection until a caller declares it;
  after selection the adapter's bounded parse is the proof.
- GGUF canonical tensor metadata reverses GGUF's fastest-axis-first
  dimensions into logical Go shape order and nests GGML quantization
  inside the storage tensor. Size-only GGML types without a decoder
  remain inspectable, but `ReadTensor` rejects them explicitly rather
  than silently expanding or packed-executing them.
- The native adapter intentionally omits a canonical tensor manifest:
  native payloads are opaque StateDict/checkpoint binaries whose
  internal tensor offsets are not part of the outer container contract.
  Tensor reads are therefore by name from the decoded state, not by
  outer-file byte range.
- ONNX external-data models are not silently absorbed by the adapter:
  constructing the ONNX adapter with external data allowed is rejected,
  and the direct importer remains the path for those models until a
  manifest can declare external files explicitly.
- Downstream work (TASK_32 HF checkpoint assembly, TASK_39–TASK_43
  format expansion) consumes one identity/lifecycle/manifest contract
  instead of negotiating three vocabularies per format.
- Existing parsers, manifests, and the TASK_19 registry keep their
  semantics; the canonical types are additive and convertible, not
  replacements.
- Every adapter declares its effective resource budgets through
  `ArtifactAdapter.Limits`. The contract does not promise budgets the
  format parser cannot enforce: each built-in adapter reports the
  intersection of its contract and parser limits, then enforces the
  remaining contract dimensions (dimension/element/metadata) against
  the parsed result before publishing a handle.

## Security impact

Detection reads at most a bounded header prefix. Manifests are treated
as untrusted: byte/count/rank/dimension/element/string limits, strict
JSON (unknown and duplicate keys rejected at every level, bounded parser
depth), digest form checks, plain basename rules for member files, and
provenance URLs with embedded credentials rejected. Errors carry stable
diagnostic codes; diagnostic messages reject path separators, URLs, and
oversized text, and a message that would leak such data is replaced with
a redacted diagnostic instead. No arbitrary pickle or Python-object
deserialization is introduced, and no adapter selection uses reflection
or plugin loading.

`ArtifactLocator` accepts only local paths; URL schemes are rejected and
the contract performs no network I/O. Remote artifacts must be
downloaded and verified by the caller first and remain untrusted after
they reach disk. Per-adapter budgets cover file/header/manifest bytes,
tensor count, rank, dimensions, elements, metadata bytes, parser depth,
decompressed bytes, and read time. `MaxDecompressedBytes == 0` means the
adapter does not decompress; an adapter that declares decompression must
declare a positive budget. Read-time budgets are applied as cooperative
`context.Context` deadlines, are not preemptive timers, and are not a
sandbox.

External PyTorch conversion remains outside core: it requires an
explicit operator trust acknowledgement and a pinned converter version,
and that acknowledgement is a statement about the execution environment,
not an OS sandbox. The core never unpickles PyTorch objects.

## Compatibility and migration

This is an additive API in `src/interop`; no existing exported symbol
changes meaning. GGUF, ONNX, and native adapters migrated
incrementally under T38.5 as thin wrappers over their existing
parsers, with direct parser/loader APIs and their tests unchanged.
`NewDefaultArtifactAdapterRegistry` now registers all four built-in
adapters; callers that need the previous SafeTensors-only surface can
construct `NewDefaultSafetensorsArtifactAdapter` in their own
registry. ONNX external-data models and GGUF size-only tensor reads
remain explicit non-claims of the adapter layer (see Consequences).

## Validation evidence

- Detection table tests: valid GGUF/native/SafeTensors headers,
  unsupported versions, truncation, zip ambiguity, override conflicts,
  ONNX-by-declaration, and extension-spoofed files.
- Manifest tests: deterministic byte-identical round-trips, unknown
  and duplicate JSON keys at top and nested levels, digest/provenance
  rejection, duplicate names, overflow, out-of-file ranges, alias
  conflicts, and legal tied aliases.
- Adapter tests: deterministic and atomic registration, version
  selection, concurrent registry use, cancellation, truncation,
  resource limits, and a real SafeTensors inspect/open/read/close
  lifecycle through the default registry.
- Security/budget tests (T38.4): budget declaration validation including
  decompression consistency, cooperative read-time expiry with late
  handle rollback, SafeTensors dimension and metadata rejection before
  payload materialization, canonical tensor dimension/element rejection,
  parser-depth rejection for both manifest types, diagnostic
  redaction/path rejection, remote-locator rejection, and honest
  SafeTensors budget declaration. `FuzzArtifactContractParsers` covers
  detection plus both manifest parsers under bounded limits.
- Conformance/status tests (T38.5): `TestArtifactAdapterConformance`
  runs one registry-level lifecycle harness over SafeTensors, GGUF,
  native, and ONNX fixtures (inspect, cancellation, malformed input,
  three open/read/close cycles, concurrent reads, owned-tensor
  survival after storage-handle close, owned-graph re-import per call, and
  use-after-close rejection). `TestDefaultArtifactAdapterRegistryStatuses`
  pins one normalized experimental status with evidence links per
  built-in adapter/version, and
  `TestArtifactAdapterStatusNormalizeAndValidate` proves provider
  status cannot overstate the registered adapter.

## Addendum — TASK_39 storage expansion (2026-12-12)

TASK_39 (checkpoint B) extended this contract without changing its
decisions above. The default registry now also registers NPY (format
majors 1..3, documented descriptor subset, no pickle/object arrays),
NPZ (container contract 1 over plain `.npy` zip entries, explicit
override required, bounded decompression with CRC verification), and
raw-manifest (`gotorch-raw-tensor` schema 1: explicit dtype, shape,
byte order, layout, offset, length, and per-file/per-tensor SHA-256;
no suffix inference). SafeTensors gained indexed-shard directory/
index locators delegated to the TASK_32 resolver and on-demand
per-tensor range reads (replacing the eager-copy loading mode of the
original adapter; the HF builder path below is unchanged), and GGUF
gained BF16 (upstream GGML type 30) as a distinct storage-decoded
type. Formats were added additively inside `ArtifactSchemaVersion`
1, with the new `zip-entry` storage encoding documenting NPZ virtual
decompressed-archive byte ranges. Evidence:
`docs/internal/audit/TASK_39_AUDIT_T39.0.md` and the TASK_39 section
of MODEL_INTEROP.
