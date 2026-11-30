# Final Review Evidence

- **Task IDs:** P13-008, P13-009
- **Review date:** 2026-11-30
- **Reviewed tree:** local `main` working tree containing all uncommitted work through P13-009
- **Scope:** published limits, support policy, migration notes, final architecture review, dependency licenses and supply-chain verification
- **Public counterparts:** `docs/public/guides/KNOWN_LIMITATIONS.md`, `docs/public/guides/SUPPORT_POLICY.md`, `docs/public/guides/MIGRATION.md`, `docs/public/guides/ARCHITECTURE_REVIEW.md`, `docs/public/guides/DEPENDENCIES.md`, `docs/public/guides/SUPPLY_CHAIN.md`, `docs/public/adr/0010-dependency-license-and-supply-chain-policy.md`

## Result

The published documentation now states what the module does not promise, which versions receive fixes, how an upgrade is performed and which architecture boundaries were reviewed. The dependency graph was reviewed and recorded: two direct modules, no transitive third-party modules, retained permissive licenses and committed module hashes. A repeatable supply-chain check enforces the recorded allowlist, rejects `replace`/`exclude`, verifies `go.sum` and `go mod verify`, checks license texts and hashes, and constrains the default and tagged import graphs.

No exported Go API changed. No commit, tag or push was created.

## Implementation

| Area | Files | Contract |
|---|---|---|
| Published limits | `docs/public/guides/KNOWN_LIMITATIONS.md` | Records prerelease maturity, CPU-only core, experimental SIMD, CBLAS-only OpenBLAS, numerical tolerances, parsing limits, simulation-only collectives and platform scope |
| Support policy | `docs/public/guides/SUPPORT_POLICY.md` | Defines supported version lines, platform roles, API classes, dependency policy, reporting and end-of-support rules |
| Migration | `docs/public/guides/MIGRATION.md` | Defines upgrade steps, version rules, source/format/runtime migrations and rollback behavior |
| Architecture review | `docs/public/guides/ARCHITECTURE_REVIEW.md`, `docs/public/guides/ARCHITECTURE.md` | Records reviewed boundaries and evidence commands; replaces the stale statement that core contracts had no implementations |
| Dependency inventory | `docs/public/guides/DEPENDENCIES.md` | Lists exact modules, versions, licenses, purposes, module hashes and license-file hashes |
| Supply-chain policy | `docs/public/guides/SUPPLY_CHAIN.md` | Records threat model, enforced controls, change procedure and limits |
| Decision record | `docs/public/adr/0010-dependency-license-and-supply-chain-policy.md` | Accepts the allowlist, notice-retention and integrity policy |
| Automation | `.github/scripts/verify-supply-chain.ps1` | Enforces allowlist, no overrides, hash integrity, license integrity and import boundaries |
| Integration | `.github/scripts/verify-release.ps1`, `.github/workflows/ci.yml`, `Makefile` | Runs the supply-chain gate in release verification, native CI and a local developer target |
| Documentation gates | `.github/scripts/validate-docs.ps1`, `docs/public/README.md`, `README.md`, `docs/public/adr/README.md`, `docs/public/guides/{API_STABILITY,PUBLISHING,SECURITY,RELEASE_ENGINEERING,AI_ECOSYSTEM}.md`, `community/RELEASE_PROCESS.md`, `CHANGELOG.md` | Requires the new public files, links them from indexes and related procedures, and rejects planning markers |

## Dependency and license findings

| Module | Version | License | License SHA-256 | Review result |
|---|---|---|---|---|
| `github.com/ebitengine/purego` | `v0.11.3` | Apache-2.0 | `b40930bbcf80744c86c46a12bc9da056641d722716c378f5659b9e555ef833e1` | Apache License 2.0 text present; no separate NOTICE file; imported only by the `gotorch_blas` build |
| `golang.org/x/sys` | `v0.50.0` | BSD-3-Clause | `911f8f5782931320f5b8d1160a76365b83aea6447ee6c04fa6d5591467db9dad` | Go Authors 3-clause BSD text present; used by CPU detection and Windows symbol lookup |

The `go.sum` entries match the module download metadata:

```text
github.com/ebitengine/purego v0.11.3 h1:OB+JLpdm7ioymhyA+6s5kbb/uOuYycAgL8NNTFc5MLg=
github.com/ebitengine/purego v0.11.3/go.mod h1:DCHPP08djqhNSoTfImcnHYQRZmd0qhakvrozqaEYhGQ=
golang.org/x/sys v0.50.0 h1:dkKZEFTEKaLr1sjhs0WiKqoi8Jj5nHbS3Njmx1UoMJs=
golang.org/x/sys v0.50.0/go.mod h1:hNLxWAXmnKAxqDtdwIYC4bM9oQPEecfsnNMuSxOs3og=
```

`go list -m all` returned only the main module and those two dependencies. The non-standard import graph for both the default and `gotorch_blas` builds stayed inside the recorded module prefixes. No `replace` or `exclude` directive was found in `go.mod`.

## Verification evidence

Commands were run from the repository root on Windows AMD64 with Go 1.27.4.

- `gofmt -l .` — empty output.
- `go test ./... -count=1` — passed for all packages.
- `go vet ./...` and `go build ./...` — passed with no output.
- `go test -tags=gotorch_blas ./...` — passed for all packages.
- `GOOS=windows GOARCH=amd64 go build ./...`, `GOOS=linux GOARCH=amd64 go build ./...`, `GOOS=linux GOARCH=arm64 go build ./...` — passed; recorded as `cross-builds ok`. These are compile checks, not native Linux execution.
- `powershell -NoProfile -File .github/scripts/verify-supply-chain.ps1 -AllowDirty` — passed: `all modules verified` and `Rantai pasok terverifikasi: 2 modul langsung, hash go.sum, hash lisensi dan batas impor sesuai.`
- `powershell -NoProfile -File .github/scripts/verify-release.ps1 -GOOS windows -GOARCH amd64 -AllowDirty` — passed. It ran package listing, tests, vet, the new supply-chain check, `CGO_ENABLED=0 -trimpath` package build, six command builds and the three published examples. Race tests were explicitly skipped on this non-Linux target.
- `powershell -NoProfile -File .github/scripts/validate-docs.ps1` — passed with and without `docs/internal/` present.
- `git diff --check` — no whitespace errors; only CRLF normalisation warnings on existing files.
- `git diff --cached --name-only` — empty. No commit, tag or push was created.

Native Linux AMD64 and Linux ARM64 execution was not available locally. The CI matrix and release verification workflow remain the evidence gates for those targets. The release and module publication workflows were not triggered because no tag was pushed.

## Public API impact

No exported Go API changed. `gotorch.Version` remains `0.1.0-alpha.1`. New files are documentation, an ADR and a verification script. The Makefile gained `supply-chain-check`. Generated release output remains ignored by `/release-artifacts/` and `/RELEASE_NOTES.md`.

## Limitations

- The license review records permissive license texts and hashes; it is not legal advice.
- No binary signing, SLSA provenance attestation or full SBOM is produced at this version. Artifact checksums and the source manifest are the available verification material.
- OpenBLAS is supplied by the deployment. Its provenance and license remain the operator's responsibility.
- Trust in the Go module proxy and checksum database is not replaced by this review.
- A stable `v1.0.0` is not claimed. An approved, fully verified immutable tag is still required.
