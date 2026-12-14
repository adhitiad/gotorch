# TASK 26 — Go Module Retraction & Release Metadata Reconciliation

> **Status:** Completed 2026-12-09 — T26.0–T26.5 verified; evidence in §6. Retract-only successor `v1.0.1` is published and Go `@latest` resolves to the supported stable `v0.2.7`.
> **Priority:** P0
> **Target branch:** `main`
> **Baseline:** stable module release `v0.2.7`, as recorded by [TASK_25.md](TASK_25.md) §6.
> **Related:** [TASK.md](TASK.md) §3.2 · [TASK_25.md](TASK_25.md) · [VERSION_AUDIT.md](../../../docs/release/VERSION_AUDIT.md) · [VERSIONING.md](../../../docs/release/VERSIONING.md)

## 1. Problem statement

TASK_25 records a concrete module-resolution anomaly: the repository's `go.mod` contains a retraction for `v1.0.0`, but the published module proxy still causes `go list -m @latest` to resolve to `v1.0.0`. The retraction was introduced from a semantically lower version, so consumers may still select a version the project considers retracted.

This workstream is narrowly about Go Module version resolution and consistency of release metadata. It is **not** a second implementation of the release pipeline, tag-signing, provenance, SBOM, or cross-platform release work already completed and recorded in TASK_25.

## 2. Goals

- Reproduce the anomaly from a clean consumer module using the public Go module proxy.
- Reconcile published versions, tags, retraction directives, root `VERSION`, `gotorch.Version`, changelog, and release metadata.
- Select a semantically valid remediation without rewriting or moving published tags.
- Prove that a new consumer resolves and installs the intended usable version.
- Keep the repository's versioning policy and public installation instructions consistent.

## 3. Checklist

### T26.0 — Reproduce and capture the consumer-resolution anomaly

- [x] Record the exact Go toolchain, GOPROXY, GOSUMDB, environment, and timestamp.
- [x] In a fresh temporary consumer module, run `go list -m -json github.com/adhitiad/gotorch@latest`.
- [x] Run `go list -m -retracted -json github.com/adhitiad/gotorch@v1.0.0` and record the retraction metadata.
- [x] Run a clean `go get`/build/test consumer flow without a local replace directive or repository checkout.
- [x] Capture proxy version-list and module metadata evidence; do not infer proxy behavior from local tags alone.

### T26.1 — Audit SemVer and published release state

- [x] Re-read [VERSION_AUDIT.md](../../../docs/release/VERSION_AUDIT.md), [VERSIONING.md](../../../docs/release/VERSIONING.md), `go.mod`, root `VERSION`, `gotorch.Version`, `CHANGELOG.md`, Git tags, GitHub Releases, proxy and checksum-database records.
- [x] Confirm the current stable release and every published version from authoritative read-backs.
- [x] Confirm the exact version that contains the effective retraction directive; a directive in a lower SemVer version cannot be assumed to govern a higher published version.
- [x] Record immutable historical artifacts; do not retag, force-push, delete, or rewrite a published version.

### T26.2 — Decide and document the retraction successor strategy

- [x] Choose a remediation version that is semantically greater than the retracted `v1.0.0` and is compatible with the module-path policy.
- [x] Evaluate whether a retraction-only successor should retract `v1.0.0` and itself, or whether a different versioning strategy is required.
- [x] Verify the chosen strategy against the current Go Module reference and an isolated proxy-backed test before publishing.
- [x] Document the effect on `@latest`, explicit version selection, pkg.go.dev, and consumer upgrade behavior.
- [x] Do not assume that publishing a higher version automatically makes the desired lower stable release the `@latest` result; prove the exact resolver outcome.

### T26.3 — Implement version metadata and policy enforcement

- [x] Update `go.mod` retraction directives only after T26.2 is approved.
- [x] Keep root `VERSION`, `gotorch.Version`, Makefile defaults, changelog, and release metadata aligned with the selected release process.
- [x] Add or extend automated checks that detect a retraction directive published only in a semantically lower version.
- [x] Ensure validation distinguishes the intended stable release from any retraction-only publication.
- [x] Preserve signed-tag immutability and existing release validation gates.

### T26.4 — Verify with a clean external consumer

- [x] Publish only through the established signed-tag and release workflow after explicit release approval.
- [x] Verify the new version and retraction metadata from proxy.golang.org and sum.golang.org; record returned origin/checksum evidence.
- [x] In a separate clean consumer, verify `go list -m @latest`, explicit installation, build, and tests.
- [x] Verify that an explicit request for the retracted version reports its retraction status.
- [x] Record both expected and observed outputs; do not mark a skipped network/proxy check as passed.

### T26.5 — Reconcile documentation

- [x] Update [TASK.md](TASK.md), [TASK_25.md](TASK_25.md), [VERSIONING.md](../../../docs/release/VERSIONING.md), installation guides, and changelog references as applicable.
- [x] Remove stale statements that conflict with the verified module version.
- [x] Keep the retracted `v1.0.0` history visible and explain the safe consumer version.
- [x] Run the repository documentation validator and relevant release/version checks.

## 4. Non-goals

- Rebuilding the release pipeline already verified by TASK_25.
- Re-signing or moving historical tags.
- Declaring a new major API release merely to solve module resolution.
- Changing the module path without a separately reviewed compatibility decision.
- Treating a local Git checkout or `replace` directive as consumer-proxy proof.

## 5. Exit criteria

- The anomaly is reproducible and its root cause is recorded.
- The chosen retraction strategy is valid under Go Module SemVer/retraction rules and has been proxy-tested.
- The repository and published metadata agree.
- A clean consumer resolves and installs the intended version without local overrides.
- Release evidence is read back from the public proxy/checksum database and recorded.
- No published tag or history was rewritten.

## 6. Evidence record

Record Go version, OS/architecture, proxy settings, tested module queries, published version, tag/commit identity, proxy origin, checksum, consumer commands, workflow run URLs, and exact pass/fail outcomes here when implementation begins.

### T26.0 evidence (2026-12-09)

Reproduction window: `2026-12-09T18:50:41+07:00` to `2026-12-09T18:51:11+07:00` (local, `+07:00`). Repository HEAD during reproduction: `92ae98fb5125be0a862e0ea3850eae7433f527f9`; `git status --porcelain` in the repository was empty. Consumers were fresh modules outside the repository under local temporary directories `t26-0-consumer` (`example.com/t26consumer`) and `t26-0-consumer-upgrade` (`example.com/t26upgrade`), created with `go mod init`, with no `replace` directive and no repository checkout.

Environment:

- `go version go1.27.4 windows/amd64`; `GOVERSION=go1.27.4`
- `GOOS=windows`, `GOARCH=amd64`; OS `Microsoft Windows NT 10.0.28000.0` (computer `HUMAS`)
- `GOPROXY=https://proxy.golang.org,direct`
- `GOSUMDB=sum.golang.org`
- `GOPATH=<local-go-path>`; `GOMODCACHE=<local-go-path>/pkg/mod` (path absolut lokal sengaja tidak dicantumkan)

Consumer-resolution results (public proxy, clean consumer):

- `go list -m -versions github.com/adhitiad/gotorch` returned `v0.1.0-alpha.1 v0.1.2-rc v0.1.2 v0.2.5 v0.2.6 v0.2.7-rc.1 v0.2.7 v1.0.0`.
- `go list -m -json github.com/adhitiad/gotorch@latest` resolved to `Version: v1.0.0`, `Query: latest`, `Time: 2026-12-01T04:39:45Z`, `GoVersion: 1.27.4`.
- `go list -m -retracted -json github.com/adhitiad/gotorch@v1.0.0` returned `Version: v1.0.0` with proxy-cache Origin hash `2a6db20040b346280fb0fcbaf13d9cf4a4246f02` and **no `Retracted` field**; the Go tool therefore did not report `v1.0.0` as retracted for this query. Per `go help list`, `-retracted` populates the `Retracted` field when a version is retracted.
- `go get github.com/adhitiad/gotorch@latest` in the fresh consumer printed only `go: added github.com/adhitiad/gotorch v1.0.0` (no retraction warning) and pinned `require github.com/adhitiad/gotorch v1.0.0` in `go.mod`, with `go.sum` entries `h1:lkbSI7vHMJ5LXzu7e6Z2mswjSCAfoRZ+qNOUZGbS9OM=` and `/go.mod h1:9U+03yBzBgULDwYZA6jUV0V/C07D8SC5mysfN6vDmBU=`.
- A consumer `main.go` printing `gotorch.Version` ran and built against that selection and printed `1.0.0`; `go vet ./...` passed silently and `go test ./...` reported `[no test files]` for the consumer module.
- Upgrade path, second clean consumer pinned at `v0.2.7`: `go list -m -u github.com/adhitiad/gotorch` printed `github.com/adhitiad/gotorch v0.2.7 [v1.0.0]`, and `go get -u github.com/adhitiad/gotorch` printed `go: upgraded github.com/adhitiad/gotorch v0.2.7 => v1.0.0`.

Proxy and checksum-database read-backs (direct HTTP, not inferred from local tags):

- `GET https://proxy.golang.org/github.com/adhitiad/gotorch/@v/list` returned eight versions: `v0.2.5`, `v1.0.0`, `v0.1.0-alpha.1`, `v0.2.6`, `v0.1.2`, `v0.1.2-rc`, `v0.2.7-rc.1`, `v0.2.7`.
- `GET .../@v/v1.0.0.info` returned `Version v1.0.0`, `Time 2026-12-01T04:39:45Z`, Origin `refs/tags/v1.0.0` at hash `2a6db20040b346280fb0fcbaf13d9cf4a4246f02`.
- `GET .../@v/v0.2.7.info` returned `Version v0.2.7`, `Time 2026-12-09T10:50:25Z`, Origin `refs/tags/v0.2.7` at hash `d26dd363d9c67fdc471df431ef396949d4c50a4e`.
- `GET .../@latest` over HTTP returned `v0.2.7` (hash `d26dd363d9c67fdc471df431ef396949d4c50a4e`) — this differs from the Go tool's `@latest` resolution (`v1.0.0`) observed above. Both raw outcomes are recorded; explaining the difference is left to T26.1/T26.2.
- `GET .../@v/v1.0.0.mod` contains no `retract` directive. `GET .../@v/v0.2.6.mod` and `GET .../@v/v0.2.7.mod` each contain `retract v1.0.0` (`gunakan v0.2.6` / `gunakan v0.2.7` respectively) — i.e. the retracting versions are SemVer-lower than `v1.0.0`.
- `sum.golang.org/lookup` records exist for both: `v1.0.0 h1:lkbSI7vHMJ5LXzu7e6Z2mswjSCAfoRZ+qNOUZGbS9OM=` (`/go.mod h1:9U+03yBzBgULDwYZA6jUV0V/C07D8SC5mysfN6vDmBU=`) and `v0.2.7 h1:+wquSixKMQXsjx2wxRK1/ISgeGoJIoc2uozJoUDCwOw=` (`/go.mod h1:bDl1gVucGac6NFuu/cZLgxftOtIGtCKXQe8Nt6Qjl7E=`).

T26.0 conclusion: the anomaly is reproduced from a clean external consumer via the public proxy. `@latest` and unpinned `-u` upgrades land on the retracted `v1.0.0`, an explicit `-retracted` query for `v1.0.0` reports no retraction, while the retract directive exists only in SemVer-lower published versions (`v0.2.6`, `v0.2.7`). No repository file was changed by the reproduction itself; the only change for T26.0 is this evidence record and the T26.0 checklist above. T26.1 audit and any remediation remain open.

### T26.1 evidence (2026-12-09)

Read-only audit, performed after T26.0 on the same day (last read-back timestamp `2026-12-09T18:52:06+07:00`; repository HEAD `92ae98fb5125be0a862e0ea3850eae7433f527f9`, with only the T26.0 evidence edit uncommitted). Sources re-read or re-fetched: `VERSION_AUDIT.md`, `VERSIONING.md`, root `go.mod` (`retract v1.0.0 // … gunakan v0.2.7`), root `VERSION` (`0.2.7-dev`), `gotorch.Version` (`0.2.7-dev`), `Makefile` (`VERSION ?= 0.2.7-dev`, `BASE_REF ?= v0.2.7`), current `CHANGELOG.md` sections (`[0.2.7]`, `[0.2.6]`, `[0.2.5]`, `[1.0.0]`, `[0.1.2]`, `[0.1.2-rc]`, `[0.1.0-alpha.1]`), local and remote Git tags, GitHub Releases via `gh` API, and proxy/checksum-database records for every published version. No tag was created, moved, deleted, or rewritten during this audit.

**Every published version (authoritative read-backs).** Eight versions exist on `proxy.golang.org` and `sum.golang.org`. `v1.0.0-rc`, `v0.2.0`, and `v0.2.4` were re-confirmed unpublished (proxy `.info` HTTP 404).

| Version | Proxy Origin commit / time | Git tag ref now (local = remote) | GitHub Release | Identity at Origin commit (`gotorch.Version` / `VERSION` / `Makefile` / CHANGELOG) | `retract v1.0.0` in published `.mod`? |
|---|---|---|---|---|---|
| `v0.1.0-alpha.1` | `1157abb` / 2026-11-27T03:19:02Z | absent (historical, audit A6) | none | `0.0.0-dev` mismatch; no `VERSION` file; no `Makefile VERSION`; no versioned section | no (`go 1.27.4`) |
| `v0.1.2-rc` | `7119548` / 2026-11-30T08:37:10Z | absent (dangling object per audit) | none | `0.1.0-alpha.1` mismatch (const and Makefile); no `VERSION` file; no versioned section | no (`go 1.27.4`) |
| `v0.1.2` | `ad5df0e` / 2026-11-30T15:01:11Z | absent (dangling object per audit) | none (audit A3) | `0.1.2` aligned (const and Makefile); no `VERSION` file (pre-policy); `[0.1.2]` present | no (`go 1.27.4`) |
| `v1.0.0` | `2a6db20` / 2026-12-01T04:39:45Z | absent | none (audit A3) | const `1.0.0` aligned; Makefile `0.1.2` mismatch; no `VERSION` file; `[1.0.0]` present | no — the retracted version's own `.mod` carries no retract (`go 1.27.4`) |
| `v0.2.5` | `7db1bc2` / 2026-12-09T06:28:22Z | present, annotated `cf98d2b`, unsigned | none | `0.2.5` aligned (const and Makefile); `[0.2.5]` absent at tag commit, added retroactively later | yes, `gunakan v0.2.5` (`go 1.27.4`) |
| `v0.2.6` | `030aaf6` / 2026-12-09T09:08:44Z | present, annotated `b777996`, signed\* | yes, stable, 34 assets, 2026-12-09T09:29:21Z | fully aligned `0.2.6` (`VERSION` file present, `BASE_REF v0.2.5`, `[0.2.6]` present) | yes, `gunakan v0.2.6` (`go 1.27`) |
| `v0.2.7-rc.1` | `fac2ba1` / 2026-12-09T09:43:52Z | present, annotated `c5fa948`, signed\* | yes, prerelease, 34 assets, 2026-12-09T10:05:53Z | fully aligned `0.2.7-rc.1` (`BASE_REF v0.2.6`, `[0.2.7-rc.1]` present) | yes, but comment is stale: `gunakan v0.2.6` (`go 1.27`) |
| `v0.2.7` | `d26dd36` / 2026-12-09T10:50:25Z | present, annotated `10be94c`, signed\* | yes, **Latest**, stable, 34 assets, 2026-12-09T11:01:29Z | fully aligned `0.2.7` (`BASE_REF v0.2.6` at tag commit; current `main` raises it to `v0.2.7` in dev form `0.2.7-dev`) | yes, `gunakan v0.2.7` (`go 1.27`) |

\* Signed-tag status per the TASK_25 `validate-release` gate evidence (TASK_25 §6). Locally, `git tag -v v0.2.7` shows an SSH signature is present but cannot be verified on this machine (`gpg.ssh.allowedSignersFile` is not configured), while `git tag -v v0.2.5` reports `no signature found` — recorded as observed, not as a local verification pass.

Checksum-database records exist for all eight versions (module `h1:`): `v0.1.0-alpha.1` `h1:9MJQElyH5GG/A1BfpUjNJuKZU4f+DpNE0AxnfU9IaTE=`; `v0.1.2-rc` `h1:wQMKlklNw6y+Z8VLLM2YiZ5U6G8WJJwmFLD+v1dkOr4=`; `v0.1.2` `h1:gxEijksaufQivu/PkmlCSMNESMFiqOJm2dEt56BtXjc=`; `v0.2.5` `h1:62G3GRz2sTknoQurFRNHqkHJH3NG/0LFhfMrJBRuxss=`; `v0.2.6` `h1:/RDgWi0prTNkGblSryVJViuGlpMqZQI1yDT3uWllS5k=`; `v0.2.7-rc.1` `h1:qcSH3doGd3Ezoc/5+yZPHvCv6zTONWpZgVNSh/nkxIw=`; `v0.2.7` `h1:+wquSixKMQXsjx2wxRK1/ISgeGoJIoc2uozJoUDCwOw=`; `v1.0.0` `h1:lkbSI7vHMJ5LXzu7e6Z2mswjSCAfoRZ+qNOUZGbS9OM=`.

**Current stable release.** `v0.2.7` is confirmed as the current stable release by converging read-backs: proxy Origin `d26dd36`, checksum record, GitHub `Latest` release (not draft, not prerelease, 34 assets), signed annotated tag `10be94c → d26dd36` identical locally and remotely, fully aligned version identity at the tagged commit, and TASK_25 §6. It is the highest SemVer *usable non-retracted* published version, but per T26.0 it is not what the Go tool resolves for `@latest` or `-u`. The highest published version by SemVer precedence remains `v1.0.0`. Current `main` sits in development form (`0.2.7-dev`) after that release.

**Exact retraction-directive location (the T26.1 confirmation).** `retract v1.0.0` is present in the published `.mod` files of `v0.2.5`, `v0.2.6`, `v0.2.7-rc.1`, and `v0.2.7`, and in the current unpublished `main` `go.mod` (`0.2.7-dev` tree). Every retract-bearing version is SemVer-lower than `v1.0.0`; no published version greater than or equal to `v1.0.0` carries the directive, and `v1.0.0.mod` itself carries none. Combined with the T26.0 consumer evidence, this confirms: **no published version currently contains a retraction directive positioned to govern `v1.0.0` resolution**, and a directive in a lower SemVer version cannot be assumed to govern the higher published `v1.0.0`. The proxy HTTP `@latest` endpoint returning `v0.2.7` while the Go tool resolves `@latest` to `v1.0.0` (T26.0) remains recorded as-is for T26.2 to address.

**Immutable historical artifacts recorded (nothing rewritten).** Proxy and checksum-database records for all eight versions above (the immutable archive for the four versions whose GitHub tag refs no longer exist); remote annotated tags `v0.2.5` (`cf98d2b → 7db1bc2`), `v0.2.6` (`b777996 → 030aaf6`), `v0.2.7-rc.1` (`c5fa948 → fac2ba1`), `v0.2.7` (`10be94c → d26dd36`), each local and remote identical; GitHub Releases for `v0.2.6`, `v0.2.7-rc.1`, and `v0.2.7` with 34 assets each; ruleset `Immutable release tags` (`28914995`, target `tag`, created `2026-12-07T14:20:21+07:00`) re-read via the GitHub API. Historical identity defects (audit A4/A5) remain as recorded in the table; they are not retroactively repaired by this audit.

### T26.2 decision record (2026-12-09)

**Chosen strategy: a retraction-only successor `v1.0.1` that retracts both `v1.0.0` and itself.** Its `go.mod` will carry two retract directives — `v1.0.0` (published prematurely; use `v0.2.7`) and `v1.0.1` (contains retractions only) — following the canonical example in the Go Modules Reference for exactly this situation (a prematurely published `v1.0.0`): *"To retract a version, a module author should add a `retract` directive to `go.mod`, then publish a new version containing that directive. The new version must be higher than other release or pre-release versions; that is, the `@latest` version query should resolve to the new version before retractions are considered. The `go` command loads and applies retractions from the version shown by `go list -m -retracted $modpath@latest`."* and *"A version containing retractions may retract itself. If the highest release or pre-release version of a module retracts itself, the `@latest` query resolves to a lower version after retracted versions are excluded."* (https://go.dev/ref/mod#go-mod-file-retract, read 2026-12-09.)

Version admissibility: `v1.0.1` is the smallest SemVer step above `v1.0.0`, exceeds every published release and prerelease (`v0.2.7-rc.1` included), and was confirmed unpublished (proxy `.info` HTTP 404 on 2026-12-09). Major `1` keeps the module path `github.com/adhitiad/gotorch` without a suffix, satisfying `VERSIONING.md` §6 with no module-path change. It also exceeds `BASE_REF v0.2.7`, satisfying the release-order rule in `VERSIONING.md` §5. No API compatibility promise is made for `v1.0.1`: it is a retraction carrier, not a supported release, so no SemVer class (patch/minor) is claimed against the `v1.0.0` tree.

**Options evaluated and rejected.**

- *Real successor `v1.0.1` (code release retracting only `v1.0.0`).* Isolated-tested (scenario B below): `@latest` resolves to `v1.0.1`. Rejected as the primary strategy because it promotes the prematurely published `1.0.x` line to the supported baseline merely to fix resolution: TASK_25 measured breaking candidates between the `v1.0.0` tree and later trees, so a patch label against `v1.0.0` would misstate compatibility under `VERSIONING.md` §3/`API_STABILITY.md`, and consumers pinned to `v0.2.7` would be upgraded onto that line. Retained only as a fallback if the owner separately decides to re-baseline support onto `1.x`.
- *Real successor `v1.1.0`.* Same baseline problem, plus a minor-release claim with no defined feature set. Rejected.
- *`v2.0.0` or higher.* Requires the `/v2` module-path suffix (Go major-version-suffix rule; `VERSIONING.md` §6) — a module-path change excluded by this task's non-goals without a separate compatibility decision. Rejected outright.
- *Next `0.x` release (e.g. `v0.2.8`) carrying the retract.* SemVer-lower than `v1.0.0`; structurally incapable of governing `@latest` (scenarios in T26.0/T26.1). Rejected.
- *No successor; declare `@latest` unsafe and pin-only.* Fails this task's exit criteria (a clean consumer must resolve the intended version without local overrides). Rejected as a final strategy; explicit-pinning guidance remains correct only until `v1.0.1` is published.

**Isolated proxy-backed verification (before any publishing).** A synthetic module `example.com/retracttest` (`const Version` only, no dependencies) was served from three isolated file proxies (`GOPROXY=file://…`, `GOSUMDB=off`, isolated `GOMODCACHE` per scenario, Go `go1.27.4 windows/amd64`, 2026-12-09 ~18:57+07:00), each with `.mod`/`.info`/`.zip`/`list`/`@latest` records: `v0.2.7` retracting `v1.0.0`, and `v1.0.0` with no retract (mirroring the real published `.mod` files from T26.1). Scenario A (current reality replica) reproduced the production outcome exactly — `@latest` → `v1.0.0`, `v1.0.0` visible in `-versions`, no `Retracted` field for `@v1.0.0` — validating fidelity of the isolated setup for go-command resolution. Observed resolver outcomes:

| Query / flow | A: current replica | B: real `v1.0.1` retracts `v1.0.0` only | C: retract-only `v1.0.1` retracts `v1.0.0` + itself (**chosen**) |
|---|---|---|---|
| `go list -m -json …@latest` | `v1.0.0` | `v1.0.1` | **`v0.2.7`** |
| `go list -m -versions` (no flag) | `v0.2.7 v1.0.0` | `v0.2.7 v1.0.1` (`v1.0.0` hidden) | `v0.2.7` only (both hidden) |
| `go list -m -retracted -json …@v1.0.0` | no `Retracted` field | `Retracted: ["use v1.0.1"]` | `Retracted: ["Published accidentally."]` |
| Clean `go get …@latest` | installs `v1.0.0` | installs `v1.0.1` | installs **`v0.2.7`** |
| Pinned `v0.2.7`, then `go list -m -u` / `go get -u` | upgrades to `v1.0.0` | upgrades to `v1.0.1` | **stays at `v0.2.7`** (no upgrade offered) |
| Explicit `go get …@v1.0.0` | installs silently | installs with `warning: … retracted by module author: use v1.0.1` | installs with `warning: … retracted by module author: Published accidentally.` |
| Pinned `v1.0.0`, then `go list -m -u` | `v1.0.0` | `v1.0.0 (retracted) [v1.0.1]` | `v1.0.0 (retracted)` with no bracket; `go get -u` warns but does **not** auto-downgrade |

The exact `@latest` outcome for the chosen strategy is therefore **proven, not assumed**: publishing the self-retracting `v1.0.1` makes a clean consumer resolve and install `v0.2.7`, the intended current stable release, with no `replace` or checkout. Consumers already pinned to `v1.0.0` are warned on update checks and explicit `get -u`, but are not auto-downgraded; the documented remedy is `go get github.com/adhitiad/gotorch@latest` (→ `v0.2.7`) or an explicit `@v0.2.7` pin. Explicit requests for `v1.0.0` or `v1.0.1` remain installable (immutability preserved) but carry the retraction warning.

**Effects by surface.**

- *`@latest` / upgrade resolution:* as proven in scenario C — `v0.2.7`, and `v0.2.7`-pinned consumers are no longer upgraded onto `v1.0.0`.
- *Explicit version selection:* unchanged availability; retracted versions warn with their rationale comments and are hidden from default `-versions` listings.
- *pkg.go.dev and the proxy `@latest` HTTP endpoint:* server-side surfaces that the isolated file-proxy test cannot prove. Expected effect (to be read back in T26.4, not assumed): latest resolves to `v0.2.7` and `v1.0.0`/`v1.0.1` render as retracted. Note the T26.0 observation that the proxy HTTP `@latest` endpoint already returned `v0.2.7` while the go command resolved `v1.0.0`; both endpoints must be re-read after publication.
- *Future releases:* every subsequently published `go.mod` must carry the retract directives for `v1.0.0` (and for `v1.0.1` while it remains the highest version, and thereafter as long as it is the loaded retract source), because retractions are loaded from the `@latest` (pre-retraction) version's `go.mod`. A future real release numbered above `v1.0.1` must repeat both retracts (without retracting itself); a future `0.x` release remains governable because `v1.0.1` stays the highest version and continues to supply the retract list. T26.3 must encode this standing rule in validation.
- *GitHub Release surface (T26.3 consideration):* the established pipeline creates a GitHub Release per tag; for this retraction-only tag the release must not be presented as a supported stable release. How the pipeline marks prerelease vs stable form for `v1.0.1` is an implementation detail gated to T26.3/T26.4 evidence, recorded here so it is not discovered after tagging.

No `go.mod`, version file, tag, or publication was changed by T26.2; the decision and its isolated proof are recorded here only, per the T26.3 gate ("update `go.mod` retraction directives only after T26.2 is approved").

### T26.3 evidence (2026-12-09)

Implemented locally after T26.2 approval (owner proceeded to T26.3). No tag was created and nothing was published; flipping `VERSION` from development form `1.0.1-dev` to the exact release form `1.0.1` remains part of the release-prep/publish step in T26.4.

**Version metadata and retract directives.**

- `go.mod`: the single `retract v1.0.0` line is now a block retracting `v1.0.0` (`dipublikasikan sebelum waktunya; gunakan v0.2.7`) and `v1.0.1` (`hanya memuat arahan retract; bukan rilis yang didukung`). `go mod tidy` canonicalized the block order (highest first); `go.sum` unchanged.
- Root `VERSION`, `gotorch.Version` (`gotorch.go`), and `Makefile` `VERSION ?=` now read `1.0.1-dev` in lockstep: the retraction successor is the set target, so per `VERSIONING.md` §4/§10 the development core follows the target. `Makefile` `BASE_REF` stays `v0.2.7` — the last supported stable release — and must not be raised to `v1.0.1` (enforced below). The polyglot fixture's `min_runtime_version` moved `0.2.7` → `1.0.1` to stay equal to the current development core, matching the precedent set when the core moved to `0.2.7`; this also means the future release-prep flip to exact `1.0.1` needs no fixture change.
- `CHANGELOG.md`: new `[1.0.1]` section carrying a `RETRACTION-ONLY` marker, stating it is not a supported release, must not be pinned, and that `Unreleased` work remains unreleased for the next numbered supported release. Existing published sections were not rewritten.
- `docs/release/VERSIONING.md`: the standing retract-successor rule (every published `go.mod` must carry the retracts forward; successor must exceed every other retracted version), the new validator checks (§9 items 7–9), and the retract-only exception to the post-publication `BASE_REF`/`VERSION` lifecycle (§10 step 5). `docs/release/RELEASE_VALIDATION.md` row 3 now names the retract-order and retracted-`BASE_REF` failure modes.

**Automated enforcement (`check-version-consistency.ps1`, +~130 lines, still under the 395-line guideline).** The script now parses all retract forms (single version, block, and closed ranges) and enforces: (1) `BASE_REF` must not point at a version covered by `go.mod` retracts; (2) in release form, the source version must exceed every other retracted version — the sole exception being the retract-only pattern (source version equals the highest retracted version, retracts itself, and still retracts something lower), which the script names explicitly in its success output so a retraction-only publication is never confused with the intended stable release; (3) in development form, no retracted version may sit above the development core, so the pre-T26.3 tree (`0.2.7-dev` + `retract v1.0.0`) fails validation — confirmed by running the extended script against the tree before alignment, which failed with exactly that one problem and no false positives, and passes after alignment with the distinct retract-only-target message. Because `validate-release-tag.ps1` already invokes this script with `-Tag` and `verify-release.ps1` invokes it as preflight, the strengthened checks inherit into the existing release gate without modifying those scripts; signature, trusted-signer, target-commit, branch, and clean-tree gates are untouched. Sandbox cases via `-SourceRoot` (2026-12-09) behaved as designed: release `1.0.1` self-retracting → pass with retract-only message; release `0.2.8` retracting `v1.0.0` → fail; dev `0.2.7-dev` retracting `v1.0.0` → fail; future real `1.0.2` carrying both retracts → pass; `BASE_REF v1.0.1` → fail; range form `[v1.0.0, v1.0.1]` successor → pass; self-retract-only `1.0.1` retracting nothing lower → fail.

**Retraction-only publication marking.** The release workflow's publish job now also treats a release as a GitHub prerelease when the generated release notes carry the `RETRACTION-ONLY` marker (in addition to the existing prerelease-tag rule), so `v1.0.1` cannot become the GitHub `Latest` stable release. Existing publish behavior, checksums, attestation, and asset staging are unchanged.

**Verification.** Extended validator passes on the aligned tree (`VERSION=1.0.1-dev`, retract-only-target message); `go test -run TestVersionMatchesVersionFile .` and the polyglot fixture test pass; full `go test ./...` passes; `gofmt -l` is clean for the touched Go file; `validate-docs.ps1` passes. No Python/YAML parser was available locally to parse `release.yml` beyond visual inspection of the three-line additive change (indentation matched); the workflow will be exercised for real only in T26.4. Remaining for T26.4: release-prep flip to exact `1.0.1`, signed tag through the established workflow after explicit release approval, and clean-consumer + proxy/pkg.go.dev read-backs (the isolated proof in T26.2 does not substitute for the public-proxy proof).

### T26.4 evidence (2026-12-09)

Executed after explicit owner approval to proceed to T26.4 (2026-12-09, ~19:00+07:00). Signing capability was probed first with a local, never-pushed probe tag (`Good "git" signature … SHA256:kN/lPfjnopM/A4/ZGB/OH286wdW6unrx2MiWMzowAuA`, matching `TAG_SIGNING.md` §2 exactly; probe deleted locally). `v1.0.1` was confirmed unused before tagging (no local/remote tag, proxy `.info` HTTP 404).

**Release preparation and main-branch gates.** Release-prep commit `be5fcc179ab1e6cd14a036b01952bd251a201524` on `main` (`chore(release): siapkan publikasi retract-only v1.0.1 (T26.4)`, 11 files: exact-form `1.0.1` metadata, retract block, validator, workflow prerelease marking, changelog/docs, and the T26.0–T26.3 records) was pushed to `origin/main`. All main-branch runs on that commit succeeded: Go CI [48297534246](https://github.com/adhitiad/gotorch/actions/runs/48297534246) (including the extended Version consistency job), Documentation validation [48297534146](https://github.com/adhitiad/gotorch/actions/runs/48297534146), License check [48297534102](https://github.com/adhitiad/gotorch/actions/runs/48297534102).

**Signed tag and tag-triggered workflows.** Annotated signed tag `v1.0.1` (object `7df6dbd69b61e378f7f00b0be012ed72cced8471` → commit `be5fcc1`) was created with `git tag -s -a v1.0.1 -m "GoTorch v1.0.1"`, verified locally before pushing (`Good "git" signature for 68454354+adhitiad@users.noreply.github.com with ED25519 key SHA256:kN/lPfjnopM/A4/ZGB/OH286wdW6unrx2MiWMzowAuA`, exit 0), and pushed. No existing tag was moved or rewritten.

- Release workflow [48298549138](https://github.com/adhitiad/gotorch/actions/runs/48298549138): **success**, all 14 jobs green (validate-release, verify matrices, SIMD, accelerator contracts, docs, release-gate, artifacts with attestation, GitHub publication). GitHub Release `v1.0.1` read back as **prerelease=true, draft=false, 34 assets**, published `2026-12-09T12:13:54Z`; `v0.2.7` remains the GitHub `Latest` release — the `RETRACTION-ONLY` notes marker worked as designed in T26.3.
- Publish Go module workflow [48298549195](https://github.com/adhitiad/gotorch/actions/runs/48298549195): attempt 1 **failed** only at the proxy-fetch step (`go mod download …@v1.0.1` → proxy `404 … invalid version: unknown revision v1.0.1` at 12:12Z, minutes after the tag push; validate and verify jobs had passed, smoke jobs were skipped). Diagnosis: proxy propagation lag, not a tree/validator defect — the tag, signature, and target commit were all verified correct, and the same fetch succeeded later. The proxy served `v1.0.1` from `2026-12-09T12:29Z` (Origin `be5fcc1`, `refs/tags/v1.0.1`); `gh run rerun 48298549195 --failed` (attempt 2) then completed with **success**, including the three-platform module smoke tests (which install the explicit tag version). The failed attempt and rerun are recorded here rather than hidden; no skipped proxy check was marked passed.

**Public proxy and checksum-database read-backs (expected → observed).**

| Check | Expected (from T26.2 scenario C) | Observed |
|---|---|---|
| Proxy `@v/list` | contains `v1.0.1` | 9 versions, including `v1.0.1` |
| Proxy `@v/v1.0.1.info` | Origin commit = prep commit | `Hash be5fcc179ab1e6cd14a036b01952bd251a201524`, `Ref refs/tags/v1.0.1`, `Time 2026-12-09T12:03:16Z` |
| Proxy `@v/v1.0.1.mod` | retract block for `v1.0.1` + `v1.0.0` | exactly that block (`hanya memuat arahan retract…` / `dipublikasikan sebelum waktunya; gunakan v0.2.7`) |
| SumDB `v1.0.1` | record exists | tree `73223384`; module `h1:vXNeuenlLFdcorFDW+GUq3yCGx9R5EnYDzXOnNF4yUY=`, `/go.mod h1:Qxo4ga95ONER17gWa4wuGG8dM2ItMkAvrFkq/lmrja4=` |
| Proxy HTTP `@latest` | `v0.2.7` | `v0.2.7` (Origin `d26dd363…`) — now agrees with the go command |

**Clean external consumer (fresh isolated module cache, `GOPROXY=https://proxy.golang.org,direct`, `GOSUMDB=sum.golang.org`, Go 1.27.4 windows/amd64, 2026-12-09T19:31+07:00).** Expected values are the T26.2 scenario-C predictions.

| Check | Expected | Observed |
|---|---|---|
| `go list -m -json …@latest` | `v0.2.7` | `v0.2.7`, `Query: latest` |
| `go list -m -versions` | `v1.0.0`/`v1.0.1` hidden | 7 unretracted versions only |
| `go list -m -retracted -versions` | all 9 shown | all 9, including `v1.0.0 v1.0.1` |
| `go list -m -retracted -json …@v1.0.0` | `Retracted` rationale present | `["dipublikasikan sebelum waktunya; gunakan v0.2.7"]`, Origin `2a6db20…` |
| `go list -m -retracted -json …@v1.0.1` | `Retracted` rationale present | `["hanya memuat arahan retract; bukan rilis yang didukung"]`, Origin `be5fcc1…` |
| `go get …@latest`, run/build/vet/test | installs `v0.2.7`; `Version` prints `0.2.7` | exactly that; vet clean, test `[no test files]` |
| Explicit `go get …@v1.0.0` | installs with retraction warning | `warning: … retracted by module author: dipublikasikan…`; `go list -m -u` shows `v1.0.0 (retracted)` |
| Explicit `go get …@v1.0.1` | installs with retraction warning | warning shown; `v1.0.1` recorded in consumer `go.mod` |
| Pinned `v0.2.7`, then `-u` | stays at `v0.2.7` (no upgrade to `v1.0.0`) | `go list -m -u` printed plain `v0.2.7`; `go get -u` left `require … v0.2.7` unchanged |

**pkg.go.dev read-back (residual discrepancy, recorded honestly).** `@v1.0.1` returned HTTP 200 after propagation (page contains a retracted indication) and `@v0.2.7` HTTP 200. However, the unversioned page still displayed `Version: v1.0.0` at read-back time (≈19:36+07:00, ~25 minutes after the proxy began serving `v1.0.1`), i.e. pkg.go.dev's cached latest pointer had not yet caught up with the proxy. Go-tool resolution is the authoritative consumer behavior and is proven correct above; pkg.go.dev's unversioned display must therefore not be treated as version truth until its cache refreshes — flagged for the T26.5 documentation reconciliation rather than claimed as fixed here.

**Post-publication lifecycle (this commit).** `VERSION`/`gotorch.Version`/`Makefile` return to development form `1.0.1-dev`; `BASE_REF` deliberately stays `v0.2.7` (the supported stable release), now also enforced by the T26.3 validator rule against retracted bases. `VERSIONING.md` §10 was clarified to match. T26.5 (documentation reconciliation across TASK.md/TASK_25/installation guides) remains open.

### T26.5 evidence (2026-12-09)

Documentation reconciliation completed against the verified post-T26.4 state (supported release `v0.2.7`; retract-only `v1.0.1` published; Go `@latest` → `v0.2.7`).

**Updated live guidance.**

- `TASK.md`: current-module-version line now states the anomaly is closed (with the pkg.go.dev lag caveat at decision time); §3.2 marks TASK_26 completed; the §3.2 closing note now scopes the planning-only warning to TASK_27–TASK_31 and records why TASK_26 alone is complete.
- `TASK_25.md`: header status and module-baseline lines now record A1's closure by TASK_26 with a pointer here; the dated §6 evidence entries are untouched historical record.
- `docs/public/guides/MIGRATION.md` (the consumer installation/upgrade guide): intro and the `v1.0.0` historical-defect row now explain the full arc — SemVer-lower retracts could not redirect `@latest`, successor `v1.0.1` retracts both versions, `@latest` resolves to `v0.2.7`, explicit retracted pins warn but install, `v1.0.0`-pinned consumers must move manually, and pkg.go.dev's unversioned page must not be trusted over `go list -m` against the proxy. The retracted `v1.0.0` history remains fully visible.
- `docs/release/VERSIONING.md`: §5 baseline example updated to `v0.2.7` (successor `v1.0.1` deliberately not a baseline); §11 step 5 gained the retract-only `BASE_REF` exception cross-reference.
- `CHANGELOG.md`: new `Unreleased` entry recording A1's closure and the validator strengthening. Published sections (`[1.0.0]`, `[0.2.6]`, `[0.2.7]`) were **not** rewritten (`VERSIONING.md` §8); their at-publication `@latest` warnings are superseded by the `[1.0.1]` section above them, the new `Unreleased` entry, and MIGRATION.md.
- `docs/release/SUPPLY_CHAIN_SECURITY.md`: the residual-uncertainty row keeps its original v0.2.6-era text and appends the TASK_26 closure in the same cell.
- `docs/release/CROSS_PLATFORM_READINESS.md`: dated addendum after the T25.8 publication-evidence paragraph recording A1's closure by TASK_26; the original paragraph is preserved verbatim as the historical record.

**Reviewed and intentionally unchanged.** `VERSION_AUDIT.md` and `CANDIDATE_RELEASE_REPORT.md` are dated point-in-time records whose `@latest` findings were correct when written; they stay unaltered and are superseded by this workstream's records. `README.md`/`README.id.md` quick-start already pin `v0.2.7` explicitly with no `@latest` claim, and `PUBLISHING.md` contains no stale `@latest` statement, so neither needed edits. A final grep for stale present-tense `@latest`-still statements (`still resolves`, `masih menunjuk`, `never rely on @latest`) leaves only the preserved historical occurrences above (published changelog sections, dated T25 reports with addenda/closure notes, and the audit), each now framed by a current pointer.

**pkg.go.dev final read-back.** The unversioned-page lag recorded in T26.4 resolved during T26.5: it still displayed `Version: v1.0.0` at 19:36–19:40+07:00 checks, but by `2026-12-09T19:41:51+07:00` it displayed `Version: v0.2.7`, and `@v1.0.1` returns HTTP 200. The displayed latest now agrees with the proxy and the go command; the MIGRATION guidance to verify via `go list -m` remains as the robust consumer practice.

**Verification.** `check-version-consistency.ps1` passes on the reconciled tree (`VERSION=1.0.1-dev`, retract-only-target message); `validate-docs.ps1` passes. Exit criteria (§5) are all met: anomaly reproduced with root cause recorded (T26.0/T26.1), strategy valid under Go SemVer/retract rules and proxy-tested before publishing (T26.2), repository and published metadata agree (T26.3/T26.4), clean consumer resolves `v0.2.7` without overrides (T26.4), public proxy/sumdb evidence read back and recorded (T26.4), and no published tag or history was rewritten (all publications used new signed tags; corrections were additive).

A documentation commit that creates this task does not satisfy any implementation checkbox above.
