# Inspection and local model registry

## Inspection

`src/inspect` reads bounded model reports without executing a model. `cmd/gotorch inspect env` reports the runtime environment and `cmd/gotorch inspect model --dir=<path>` reports recognized artifacts and issues. Untrusted paths and malformed files are rejected with wrapped sentinel errors.

## Registry

`src/registry` defines a versioned, bounded registry document (schema v1 readable, v2 written). Entries carry a name, version, directory, description and artifact digests; optional v2 metadata fields include `revision`, `tags`, `aliases`, `metadata`, `license`, `runtime`, `architecture`, `tokenizer`, `dtype`, `artifact_format`, and `manifest`. Parsing rejects unknown fields, unsupported schema versions, path traversal, duplicate names/tags/aliases/revisions, invalid digests, credential-like metadata keys, and limit breaches. Artifact checksums are integrity verification only; a checksum is not identity authentication or a signature. The package also provides deterministic `ContentID()` (integrity identity derived from validated metadata/artifact digests), merge/dedup helpers, and a bounded in-memory `EntryCache` with FIFO eviction.

```bash
go run ./cmd/gotorch registry list --file=<registry.json>
go run ./cmd/gotorch registry verify --file=<registry.json>
```
`registry verify` checks that each declared artifact exists inside its entry directory and matches its digest. It reports a failed check without panicking and without relaxing the parser.

## Verification

```bash
go test ./src/inspect ./src/registry ./cmd/gotorch -count=1
```