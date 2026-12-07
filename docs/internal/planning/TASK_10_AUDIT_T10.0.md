# TASK 10 Audit — T10.0 Developer Experience

> Date: 2026-12-07
> Scope: evidence-based audit for TASK_10 / T10.0 (CLI, registry, inspector, profiler, extension, docs, examples, contributor workflow).
> Status: audit snapshot (not a completion claim for all T10.0 acceptance).

## 1. Automated evidence (local)

Focused package tests (Windows AMD64, local):

```powershell
go test ./src/cli ./src/registry ./src/inspect ./src/profiler ./src/extension ./cmd/gotorch -count=1
```

Result: PASS (cli, registry, inspect, profiler, extension, cmd/gotorch).

## 2. Surface inventory

### CLI (`src/cli`, `cmd/gotorch`)
- Stable contract present: JSON/text envelope (`SchemaVersion=1`), `ParseFormat`, status/error codes (`invalid_argument`, `unknown_command`, `execution_failed`), exit codes (0/1/2).
- Registered commands in `cmd/gotorch/main.go`: `version`, `help`, `tokenize`, `env`, `model`, `registry`, `profile`.
- `model --verify` exists (offline bundle manifest/checksum verification via `inspect.Bundle` / `interop.ReadModelBundlePlan`).
- Registry command supports local metadata workflows (`init/list/show/put/remove/verify`) against local JSON registry file (default `models.json`).
- CLI tests exist (`cmd/gotorch/*_test.go`, integration/profile/inspect/registry tests).

### Registry (`src/registry`)
- Local metadata registry with schema version, bounded limits, relative-path validation, SHA-256 digest validation, deterministic save/load.
- Verify path checks recorded artifact digests (`registry.Verify*`).
- No remote hub client/provider/auth/download/cache/revision-pinning API found.
- No immutable revision object model beyond entry name/version fields; no content-addressed artifact identity layer beyond recorded digests.

### Inspector (`src/inspect`)
- Environment diagnostics (`Environment()`), model metadata inspection (`Model()`), and bundle verification (`Bundle()` offline).
- Bounded file reads/limits used by inspect paths.
- `inspect.Bundle` is offline and does not load tensor weights.

### Profiler (`src/profiler`)
- Compile/plan profiling and memory estimates (`ProfilePlan`, `RecordProfile`, JSON formatting) with tests.
- Reports are local structured diagnostics; no unified remote/runtime/model-hub report surface.

### Extension (`src/extension`)
- Descriptor + registry with API version/contract validation and bounded registration.
- Tests cover descriptor/registry/integration/example cases.
- No untrusted-code sandbox/process-isolation runtime; no custom operator/kernel backend registration API in this package.

### Docs/contracts
- Public contracts exist: `CLI_CONTRACT.md`, `INSPECTION_REGISTRY.md`, `EXTENSION_POLICY.md`, `PROFILER.md`, `MODEL_INTEROP.md`, `API_STABILITY.md`.
- `ACCELERATOR_EVIDENCE.md` now separates detected/probed vs executable hardware backend (OpenCL probing is probing-only).

### Examples/templates/contributor workflow
- No top-level `examples/` directory content; executable examples live under `cmd/examples` (and other `cmd/*`).
- Contributor workflow assets exist: `.github/ISSUE_TEMPLATE/*`, `PULL_REQUEST_TEMPLATE.md`, `CODEOWNERS`, `CONTRIBUTING.md`, workflows/scripts.
- API docs/guides exist under `docs/public/`, but not all existing commands/examples have a documented automated smoke-test matrix in one place.

## 3. Drift / gaps (T10-relevant)

1. **Command coverage vs ecosystem goal:** CLI covers core inspect/profile/registry/tokenize/version but no `validate/convert/benchmark/serve` commands (some workflows exist elsewhere, not as unified CLI contracts).
2. **Local registry vs Model Hub:** registry is local metadata+digest verification only; missing immutable revisions, tags/aliases, content-addressed identity, model bundle cache/eviction policy, remote provider-neutral hub.
3. **Extension gap:** descriptor registry exists, but custom op registration/shape-dtype inference/kernel backend registration/conformance suite/sandbox boundary are not implemented.
4. **DX proof gap:** tests pass for packages, but T10.0 acceptance requires automated smoke tests for *all existing commands and public examples* and fresh-install/clean-environment checks; not fully evidenced.
5. **Docs/behavior mapping:** contracts exist, but a command-by-command smoke matrix and drift table should be made explicit (this audit is the starting point).

## 4. T10.0 checklist status proposal (evidence-based)

- [x] Audit CLI, registry, inspector, profiler, extension descriptor, API docs, examples, templates, and contributor workflow. Evidence: this audit + package test run above.
- [x] Map current behavior to public contracts and identify drift. Evidence: Section 2-3 mapping/gaps.
- [ ] Test fresh install, first model inspect, local registry push/pull, and extension loading in clean environments. Not run as clean-environment E2E.
- [ ] Identify missing developer tools without duplicating existing CLI commands. Partially identified (Section 3), needs explicit scoped backlog without duplication.

## 5. Next safe step

Create a command/example smoke matrix (existing commands only) and run it locally; then extend with clean-environment workflow checks before marking T10.0 acceptance complete.
## 6. Local clean-temp smoke (2026-12-07, same module checkout)

Commands run with clean temp artifact dirs under `%TEMP%`:
- `go run ./cmd/gotorch --format=json version` PASS
- `go run ./cmd/gotorch --format=json env` PASS
- `go run ./cmd/gotorch --format=json model --dir <temp model dir>` PASS with valid minimal config; invalid config returned structured `execution_failed`.
- Registry CLI smoke: `registry list/verify` PASS against temp `models.json` containing demo artifact digest.

Gaps observed:
- `registry init/put/show/remove` (and push/pull workflow) not present in CLI; only `list/verify`.
- Extension "loading" is compile-time/in-process registration; no clean-environment external plugin load flow.