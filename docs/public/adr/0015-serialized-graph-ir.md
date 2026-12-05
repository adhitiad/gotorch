# ADR-0015: Versioned serialized Graph IR format

- Status: Accepted
- Date: 2026-12-05

## Context

The compiler graph IR is in-memory only. Graphs cannot be stored, transmitted, inspected across processes, or used as stable cache artifacts. Any serialized form is untrusted input on decode: graph definitions may come from files, model artifacts, or remote callers, so decoding must be bounded, strict, and free of arbitrary type reconstruction.

Compatibility is governed by `compiler.IRVersion` (currently 1) and the SemVer policy in ADR-0009. A serialized format therefore needs an explicit version, rejection rules for mismatched versions, integrity verification, and hard limits on every attacker-controlled count and length that is evaluated before allocation.

## Decision

Adopt a deterministic JSON envelope as serialized Graph IR format version 1:

- Envelope: `format` (`gotorch-graph-ir`), `version` (the graph IR version), `sha256` (hex digest of the exact payload bytes), and `payload`.
- Payload: graph name, next node/value IDs, values (ID, dtype name, shape, layout name, device kind/ID, alias flag, parameter/mutable marks), nodes (ID, op, input/output value IDs, typed attributes in sorted name order), and constant values sorted by value ID.
- Decoding is strict: unknown fields at every level are rejected, attribute values decode only into a whitelist of Go types (`bool`, `string`, `int`, `int64`, `float32`, `float64`, `[]OpType`, `[]float64`, `[]string`, `[]int`), float values are encoded as decimal strings so Inf/NaN constants round-trip, and the SHA-256 integrity digest is verified before the payload is interpreted.
- Hard limits are enforced before reconstruction work proportional to attacker-controlled counts where practical, and always before allocation of the rebuilt graph: input size, node/value counts, shape rank, graph name and attribute string lengths, attributes per node, and total constant elements.
- Reconstruction preserves node/value IDs and next-ID counters, derives producers from node outputs, rebuilds the derived `_constant_value` attribute for constant nodes, assigns a fresh process-local `GraphID`, and validates the rebuilt graph with the normal arity/semantic contract checks before returning it.
- Encoding is deterministic: equal graphs produce byte-identical output, and decode-then-encode is byte-identical.

Versioning rules:

- The envelope `version` is the graph IR version. Decoders reject any version other than the current `IRVersion` with an explicit unsupported-version error; there is no silent best-effort decode.
- Additive operator registration remains backward compatible and does not require a version bump, matching the in-memory policy.
- Removing or renaming an operator, changing arity/dtype/attribute semantics, changing value identity, or changing the meaning of a serialized field requires an `IRVersion` bump and a format revision in the same change.
- Because the decoder is strict, even additive payload fields require a version bump; unknown fields are never ignored.

## Alternatives

- Go `encoding/gob`: rejected. It is Go-specific, decodes into caller-shaped types, and makes strict unknown-field rejection and cross-version rules harder to reason about.
- A new binary format or protobuf dependency: rejected for now. It adds dependency and tooling surface before the format has consumers that need compactness; JSON plus hard limits is sufficient and inspectable.
- Serializing only structure without constant payloads: rejected as the sole mode. Constants are part of executable graphs (constant folding and constant execution), but they are now explicitly bounded and counted like every other input dimension.
- Accepting unknown fields for forward compatibility: rejected. Strict rejection gives deterministic security behavior; compatibility is handled by explicit versioning instead.

## Consequences

- Graphs become storable and inspectable artifacts with integrity checking, and the compile cache can key on recomputed fingerprints of decoded graphs.
- Deserialized graphs get fresh process-local `GraphID` values; node/value IDs are preserved for within-graph references and diagnostics.
- Attribute values outside the whitelist (for example `uint64` or nested maps) cannot be serialized and fail explicitly at encode time instead of being silently dropped.
- The derived `_constant_value` node attribute is not stored; the constant table is canonical and the attribute is rebuilt on decode. A manually diverged `_constant_value` attribute is normalized away.
- Empty attribute slices decode as nil; this normalization is part of format version 1.

## Security impact

Serialized graphs are untrusted input. The decoder enforces byte, count, rank, string-length, attribute-count, and constant-element limits; verifies the payload digest before interpretation; rejects unknown fields, duplicate IDs, unknown value/node references, multiple producers, invalid dtypes/layouts/devices, and overflow-prone shapes through the normal graph validation path. No arbitrary Go types, code execution, or reflection-driven construction is involved. Digest verification detects corruption and tampering in transit or at rest but is not a signature: authenticity still requires transport or storage protections outside this format.

## Compatibility and migration

Format version 1 corresponds to `IRVersion` 1. Graphs serialized by this version decode only on builds whose `IRVersion` is 1; a future bump must either keep a migration decoder for version 1 or reject it explicitly with the unsupported-version error — never silently. No existing serialized artifacts exist before this decision, so there is no legacy corpus to migrate.

## Validation evidence

- Round-trip tests: fingerprint preservation, ID and next-ID preservation, byte-identical re-encode, uninferred graphs, folded constants, and Inf/NaN constants.
- Rejection tests: corrupt JSON, unknown format, version mismatch, payload tampering (digest mismatch), unknown payload fields, overlong names, negative/overflowing shapes, and duplicate IDs.
- Native CI and `validate-docs.ps1` must pass on the implementing commit.
