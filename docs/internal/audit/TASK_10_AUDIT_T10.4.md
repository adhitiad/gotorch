# TASK 10 Audit — T10.4 Local Model Hub evolution

> Date: 2026-12-07
> Scope: audit for TASK_10 / T10.4.
> Status: audit snapshot.

## 1. Existing local registry (code)

- `src/registry` stores local metadata in JSON (`SchemaVersion=1`, default `models.json`).
- Entry fields: `name`, `version` (major.minor.patch), `directory` (relative), `description`, `artifacts[{path,digest}]`.
- Validation/bounds: max entries/artifacts/name/version/description/path bytes; relative path safety; lowercase hex SHA-256 digest.
- Operations: `NewRegistry`, `Put/Get/Remove/List`, `Save/Load`, `Verify/VerifyEntry` (digest verification), CLI `registry init/list/show/put/remove/verify`.
- Local and offline; no network/provider.

## 2. Gaps against T10.4

1. No immutable revisions (revision IDs) / tags / aliases.
2. No content-addressed artifact identity model (digests exist but are not used as canonical content IDs).
3. No full model bundle manifest integration (config/tokenizer/weights/compat manifest/runtime-cache files as one bundle record).
4. No import/export, deduplication, cache policy, eviction.
5. Missing tracked metadata: architecture, tokenizer, dtype, artifact format, license, revision, supported runtime.
6. Need explicit guardrail in docs/API: checksum != identity authentication/signature.

## 3. Safe next step

- Extend schema (versioned) with optional revision/tags/aliases/metadata fields + strict validation.
- Add content-addressed artifact index and immutable revision records.
- Add bounded import/export and cache eviction with tests.
## 4. Schema v2 progress (2026-12-07)

- Implemented schema v2 in `src/registry`: read v1+v2, write v2.
- Added optional bounded fields: `revision`, `tags[]`, `aliases[]`, `metadata{}`, `license`, `runtime`.
- Strict validation: slug/size/count limits, duplicate tag/alias rejection, global alias/name conflict rejection, global duplicate revision rejection, credential-like metadata key rejection.
- Checksum remains integrity verification only (not identity authentication/signature); documented in code/docs.
- Tests: `go test ./src/registry -count=1` PASS (includes v1 read/v2 write round-trip, unknown field rejection, duplicate tag/alias/revision and credential-key metadata rejection).
## 5. Follow-up (2026-12-07)

- Added explicit optional fields: `architecture`, `tokenizer`, `dtype`, `artifact_format`, `manifest` (schema v2, strict validation).
- Added deterministic `Entry.ContentID()` (integrity identity, not auth/signature).
- Added `Merge/MergeDedup` and bounded `EntryCache` (FIFO eviction by max entries/bytes).
- Tests added and passing: `go test ./src/registry -count=1`.
- Remaining: full immutable revision workflow (append-only/addressing), full bundle manifest validation integration, disk artifact cache/import-export CLI workflow, full CAS.