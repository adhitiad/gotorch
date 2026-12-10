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
- **First slice.** Exactly one built-in adapter is registered by this
  decision: SafeTensors (`NewDefaultArtifactAdapterRegistry`). It
  reuses `decodeSafetensorsHeader`/`ReadSafetensorsFile`, reports
  eager-copy loading, and reports assemblable/executable/trainable as
  false. GGUF, ONNX, and native adapters migrate onto the contract
  incrementally under TASK_38 T38.5 without changing their parsers.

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

- SafeTensors files can be content-detected, inspected (header-only),
  and read tensor-by-tensor through one registry without any filename
  trust, while GGUF/ONNX/native remain detectable but honestly
  `not_registered` until their adapters migrate.
- Downstream work (TASK_32 HF checkpoint assembly, TASK_39–TASK_43
  format expansion) consumes one identity/lifecycle/manifest contract
  instead of negotiating three vocabularies per format.
- Existing parsers, manifests, and the TASK_19 registry keep their
  semantics; the canonical types are additive and convertible, not
  replacements.

## Security impact

Detection reads at most a bounded header prefix. Manifests are treated
as untrusted: byte/count/rank/string limits, strict JSON (unknown and
duplicate keys rejected at every level), digest form checks, plain
basename rules for member files, and provenance URLs with embedded
credentials rejected. Errors carry stable diagnostic codes and never
echo file contents, credentials, or local paths. No arbitrary pickle
or Python-object deserialization is introduced, and no adapter
selection uses reflection or plugin loading.

## Compatibility and migration

This is an additive API in `src/interop`; no existing exported symbol
changes meaning. Migration of GGUF/ONNX/native adapters is incremental
(T38.5): each existing parser gains a thin adapter that reports its
real capabilities and loading mode, with its current tests kept green.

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
