# TASK 26 — Go Module Retraction & Release Metadata Reconciliation

> **Status:** Planned — documentation and acceptance specification only; no remediation is claimed.
> **Priority:** P0
> **Target branch:** \`main\`
> **Baseline:** stable module release \`v0.2.7\`, as recorded by [TASK_25.md](TASK_25.md) §6.
> **Related:** [TASK.md](TASK.md) §3.2 · [TASK_25.md](TASK_25.md) · [VERSION_AUDIT.md](../../../release/VERSION_AUDIT.md) · [VERSIONING.md](../../../release/VERSIONING.md)

## 1. Problem statement

TASK_25 records a concrete module-resolution anomaly: the repository's \`go.mod\` contains a retraction for \`v1.0.0\`, but the published module proxy still causes \`go list -m @latest\` to resolve to \`v1.0.0\`. The retraction was introduced from a semantically lower version, so consumers may still select a version the project considers retracted.

This workstream is narrowly about Go Module version resolution and consistency of release metadata. It is **not** a second implementation of the release pipeline, tag-signing, provenance, SBOM, or cross-platform release work already completed and recorded in TASK_25.

## 2. Goals

- Reproduce the anomaly from a clean consumer module using the public Go module proxy.
- Reconcile published versions, tags, retraction directives, root \`VERSION\`, \`gotorch.Version\`, changelog, and release metadata.
- Select a semantically valid remediation without rewriting or moving published tags.
- Prove that a new consumer resolves and installs the intended usable version.
- Keep the repository's versioning policy and public installation instructions consistent.

## 3. Checklist

### T26.0 — Reproduce and capture the consumer-resolution anomaly

- [ ] Record the exact Go toolchain, GOPROXY, GOSUMDB, environment, and timestamp.
- [ ] In a fresh temporary consumer module, run \`go list -m -json github.com/adhitiad/gotorch@latest\`.
- [ ] Run \`go list -m -retracted -json github.com/adhitiad/gotorch@v1.0.0\` and record the retraction metadata.
- [ ] Run a clean \`go get\`/build/test consumer flow without a local replace directive or repository checkout.
- [ ] Capture proxy version-list and module metadata evidence; do not infer proxy behavior from local tags alone.

### T26.1 — Audit SemVer and published release state

- [ ] Re-read [VERSION_AUDIT.md](../../../release/VERSION_AUDIT.md), [VERSIONING.md](../../../release/VERSIONING.md), \`go.mod\`, root \`VERSION\`, \`gotorch.Version\`, \`CHANGELOG.md\`, Git tags, GitHub Releases, proxy and checksum-database records.
- [ ] Confirm the current stable release and every published version from authoritative read-backs.
- [ ] Confirm the exact version that contains the effective retraction directive; a directive in a lower SemVer version cannot be assumed to govern a higher published version.
- [ ] Record immutable historical artifacts; do not retag, force-push, delete, or rewrite a published version.

### T26.2 — Decide and document the retraction successor strategy

- [ ] Choose a remediation version that is semantically greater than the retracted \`v1.0.0\` and is compatible with the module-path policy.
- [ ] Evaluate whether a retraction-only successor should retract \`v1.0.0\` and itself, or whether a different versioning strategy is required.
- [ ] Verify the chosen strategy against the current Go Module reference and an isolated proxy-backed test before publishing.
- [ ] Document the effect on \`@latest\`, explicit version selection, pkg.go.dev, and consumer upgrade behavior.
- [ ] Do not assume that publishing a higher version automatically makes the desired lower stable release the \`@latest\` result; prove the exact resolver outcome.

### T26.3 — Implement version metadata and policy enforcement

- [ ] Update \`go.mod\` retraction directives only after T26.2 is approved.
- [ ] Keep root \`VERSION\`, \`gotorch.Version\`, Makefile defaults, changelog, and release metadata aligned with the selected release process.
- [ ] Add or extend automated checks that detect a retraction directive published only in a semantically lower version.
- [ ] Ensure validation distinguishes the intended stable release from any retraction-only publication.
- [ ] Preserve signed-tag immutability and existing release validation gates.

### T26.4 — Verify with a clean external consumer

- [ ] Publish only through the established signed-tag and release workflow after explicit release approval.
- [ ] Verify the new version and retraction metadata from proxy.golang.org and sum.golang.org; record returned origin/checksum evidence.
- [ ] In a separate clean consumer, verify \`go list -m @latest\`, explicit installation, build, and tests.
- [ ] Verify that an explicit request for the retracted version reports its retraction status.
- [ ] Record both expected and observed outputs; do not mark a skipped network/proxy check as passed.

### T26.5 — Reconcile documentation

- [ ] Update [TASK.md](TASK.md), [TASK_25.md](TASK_25.md), [VERSIONING.md](../../../release/VERSIONING.md), installation guides, and changelog references as applicable.
- [ ] Remove stale statements that conflict with the verified module version.
- [ ] Keep the retracted \`v1.0.0\` history visible and explain the safe consumer version.
- [ ] Run the repository documentation validator and relevant release/version checks.

## 4. Non-goals

- Rebuilding the release pipeline already verified by TASK_25.
- Re-signing or moving historical tags.
- Declaring a new major API release merely to solve module resolution.
- Changing the module path without a separately reviewed compatibility decision.
- Treating a local Git checkout or \`replace\` directive as consumer-proxy proof.

## 5. Exit criteria

- The anomaly is reproducible and its root cause is recorded.
- The chosen retraction strategy is valid under Go Module SemVer/retraction rules and has been proxy-tested.
- The repository and published metadata agree.
- A clean consumer resolves and installs the intended version without local overrides.
- Release evidence is read back from the public proxy/checksum database and recorded.
- No published tag or history was rewritten.

## 6. Evidence record

Record Go version, OS/architecture, proxy settings, tested module queries, published version, tag/commit identity, proxy origin, checksum, consumer commands, workflow run URLs, and exact pass/fail outcomes here when implementation begins.

A documentation commit that creates this task does not satisfy any implementation checkbox above.
