# Inspection and local model registry

## Inspection

`src/inspect` reads bounded model reports without executing a model. `cmd/gotorch inspect env` reports the runtime environment and `cmd/gotorch inspect model --dir=<path>` reports recognized artifacts and issues. Untrusted paths and malformed files are rejected with wrapped sentinel errors.

## Registry

`src/registry` defines a versioned, bounded registry document (schema v1 readable, v2 written). Entries carry a name, version, directory, description and artifact digests; optional v2 metadata fields include `revision`, `tags`, `aliases`, `metadata`, `license`, `runtime`, `architecture`, `tokenizer`, `dtype`, `artifact_format`, and `manifest`. Parsing rejects unknown fields, unsupported schema versions, path traversal, duplicate names/tags/aliases/revisions, invalid digests, credential-like metadata keys, and limit breaches. Entries are append-only by name (no in-place replacement API) and `Resolve` accepts a name, alias, or `name@revision` reference. `Verify` checks contained artifact digests and, when `manifest` is declared, validates that the manifest file exists and performs end-to-end bundle-manifest validation for GoTorch model bundles (`ReadModelBundlePlan`). Artifact checksums are integrity verification only; a checksum is not identity authentication or a signature. The package also provides deterministic `ContentID()`/`ContentAddress()` (`sha256:<hex>`, integrity identity derived from validated metadata/artifact digests), a local bounded `CAS` blob store (`Put`/`PutFile`/`Open`/`Verify`/`Has`, atomic writes, digest verification), merge/dedup helpers, and a bounded in-memory `EntryCache` with FIFO eviction. CLI `gotorch registry` supports `list`, `verify`, `import --file --from [--dedup]`, `export --file --out [--name]`, `cache-put --file --name --cas`, and `cache-verify --cas --address` for local offline workflows. `LoadBundle` resolves a registry entry and validates/loads the model bundle plan end-to-end (`interop.ReadModelBundlePlan`) without loading tensor weights.

```bash
go run ./cmd/gotorch registry list --file=<registry.json>
go run ./cmd/gotorch registry verify --file=<registry.json>
```
`registry verify` checks that each declared artifact exists inside its entry directory and matches its digest. It reports a failed check without panicking and without relaxing the parser.

## Remote Hub (optional)

`src/hub` defines the optional, provider-neutral contract for distributing model artifacts. It contains no vendor transport: an application supplies a `Source` adapter (which performs the actual IO for one pinned revision) and, optionally, an `AuthAdapter`. The core `Fetcher` then enforces the security and resource rules below.

- **Revision pinning:** `ArtifactRef.Revision` is an immutable `RevisionID`; mutable references such as `latest` are rejected by validation, so a fetch always targets a pinned revision.
- **Authentication only through explicit adapters:** credentials enter solely through an `AuthAdapter` (for example `TokenAdapter` over a `TokenProvider`). The core reads no environment variables or credential files. `AuthMaterial` keeps the secret private, redacts itself for every `fmt` verb, rejects control characters and whitespace (header injection), and `TokenAdapter` scrubs the token from provider errors.
- **Integrity verification:** the SHA-256 digest of the downloaded bytes must match the checksum pinned in the request or declared by the source; a mismatch returns `hub.ErrChecksumMismatch` and the partial data is discarded. A checksum proves integrity only, not authentication or provenance.
- **Resumable download and cache:** partial data is kept in a disk cache keyed by validated provider/model/revision components; a retry reopens the source at the partial offset, and a completed, verified artifact is reused on later fetches. Cache paths are built only from validated components and verified to stay under the cache root.
- **Bounded retries and storage:** `FetchPolicy` caps artifact bytes, retry count, backoff, and total cache bytes (oldest verified artifacts are evicted first). Transient source failures (`hub.NewTransientError`) are retried; permanent errors fail immediately, and context cancellation stops the fetch.
- **Decompression bounds:** the byte limit applies to the decoded stream the adapter returns, so transparently decompressed responses are bounded by the same cap.
- **Model card metadata:** an optional bounded JSON model card (`license`, `name`, `description`, `architecture`, `tags`) is validated with a closed field set, duplicate rejection, and string limits; `LicenseDisplay` renders the license for user-facing output.

Provider-specific behavior (URLs, vendor headers, signing) belongs to the adapter package, never to `src/hub`. The hub contract does not execute artifact contents.

## Verification

```bash
go test ./src/inspect ./src/registry ./src/hub ./cmd/gotorch -count=1
```