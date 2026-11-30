# Inspection and local model registry

## Inspection

`src/inspect` reads bounded model reports without executing a model. `cmd/gotorch inspect env` reports the runtime environment and `cmd/gotorch inspect model --dir=<path>` reports recognized artifacts and issues. Untrusted paths and malformed files are rejected with wrapped sentinel errors.

## Registry

`src/registry` defines a versioned, bounded registry document. Entries carry a name, version, directory, description and artifact digests. Parsing rejects unknown fields, unsupported schema versions, path traversal, duplicate names, invalid digests and limit breaches.

```bash
go run ./cmd/gotorch registry list --file=<registry.json>
go run ./cmd/gotorch registry verify --file=<registry.json>
```
`registry verify` checks that each declared artifact exists inside its entry directory and matches its digest. It reports a failed check without panicking and without relaxing the parser.

## Verification

```bash
go test ./src/inspect ./src/registry ./cmd/gotorch -count=1
```