# Off-task work log

This file records completed work that does **not** map to a task ID in [`TASK.md`](TASK.md). It is an event log, not a second roadmap: it never carries phase status and never invents task IDs. An item that later becomes a canonical task should be marked superseded by that task ID in `TASK.md`.

## Entry format

```markdown
### OFF-YYYYMMDD-NNN — Short title
- Date: YYYY-MM-DD
- Reason off-task: why no task ID in TASK.md applies
- Scope: what changed
- Files: changed paths
- Verification: exact commands and results
- Status: completed | superseded by <task ID>
```

## Entries

### OFF-20261128-001 — Mandatory checklist and off-task logging rule
- Date: 2026-11-28
- Reason off-task: documentation and agent-rule maintenance; no P0–P13 task ID covers this change.
- Scope: every completed task must have its matching checkbox ticked in `TASK.md` after verification; work without a task ID must be logged here. The rule is added to `AGENTS.md`, `.agent/rules/07-documentation-and-roadmap.md`, `.agents/skills/implement-phase/SKILL.md` and `TASK.md`.
- Files: `AGENTS.md`, `.agent/rules/07-documentation-and-roadmap.md`, `.agents/skills/implement-phase/SKILL.md`, `docs/TASK.md`, `docs/off-task.md`, `docs/README.md`.
- Verification: documentation-only change; repository Go checks were run to confirm no source regression, and relative documentation links were reviewed.
- Status: completed

### OFF-20261128-002 — Dataset formatter and normalizer
- Date: 2026-11-28
- Reason off-task: no P0–P13 task ID covers dataset formatting and normalization utilities; all P6 tasks (P06-001 through P06-013) are already marked complete.
- Scope: added `DatasetFormatter` for structuring samples into a fixed field order with required-field validation, and `DatasetNormalizer` for min-max/z-score numeric normalization and text normalization (lowercase, trim, collapse whitespace). Both are context-aware, use defensive copies, validate inputs against `errs` sentinels, and are safe for concurrent calls.
- Files: `src/data/dataset_formatter.go`, `src/data/dataset_normalizer.go`, `src/data/dataset_formatter_test.go`, `src/data/dataset_normalizer_test.go`.
- Verification: `gofmt -l .` empty; `go test ./... -count=1` all packages pass; `go vet ./...` clean; `go test -tags=gotorch_blas ./... -count=1` all packages pass; cross-builds for Windows AMD64, Linux AMD64, Linux ARM64 with `CGO_ENABLED=0` all pass; `git diff --check` clean. All new files under 395 lines.
- Status: completed

### OFF-20261130-001 — Multilingual per-package usage guides
- Date: 2026-11-30
- Reason off-task: no P0–P13 task ID covers user-facing usage documentation; no roadmap checkbox was added or ticked.
- Scope: added `docs/usage/{id,en,jp,zh}/` with 31 files each — one topic per 24 `src/` packages, the root facade and five `cmd/` executables, plus a language index. Status comes from `TASK.md`; the original snapshot was stale and was corrected by the synchronisations recorded below. Unimplemented APIs are labelled hypothetical/non-compilable. Added discoverability links in root `README.md` and `docs/FILE_MAP.md`. Also recorded that GPU/TPU/NPU execution is unsupported and absent from the P0–P13 task list in each language index and platform topic. A later synchronisation updated the root `README.md` status paragraph, the `docs/TASK.md` phase header, and all four `interop.md` pages after `P11-005`–`P11-009` were checked: the ONNX example now uses the real `ImportONNX`/`ExportONNX` API, the sharded Safetensors index APIs are documented as available, and the only hypothetical block covers `P11-010`–`P11-011`. A subsequent consistency pass corrected the `.agents/skills/` path and implementation-status line in `docs/FILE_MAP.md`, marked the README compute-priority note as historical, clarified the hypothetical-example wording, and fixed the stale `planned` comment above `operatorMatrix`. A final low-severity pass normalised the Japanese `契約` headings, the `P0–P13` status labels, the language-list self links, and four Indonesian typos.
- Files: `docs/usage/id/*.md`, `docs/usage/en/*.md`, `docs/usage/jp/*.md`, `docs/usage/zh/*.md`, `README.md`, `docs/FILE_MAP.md`, `docs/TASK.md`, `docs/off-task.md`, `src/interop/operator_matrix.go`.
- Verification: a PowerShell script originally extracted 25 complete `go` examples from `docs/usage/id/*.md` into a temporary module; `go build <25 example packages>` exited 0 and `go run` of every example had 0 failures (the initial 25-example build used a temporary mirror that excluded the then-uncommitted `src/interop/onnx*.go` files, so it did **not** cover the final ONNX/interop code; see the 26-example rebuild below for current coverage). After the status synchronisation, the temporary module's `replace` was pointed at the current repository and all 26 complete examples, including the new ONNX import/export example, were rebuilt against HEAD `868a720`: `go build` exited 0 and `go run` reported 0 failures. A relative-link check over prose-only content reported 31/31 files per language, 0 empty files and 0 broken links. A byte-for-byte comparison of all fenced code blocks across `id`, `en`, `jp` and `zh` reported 0 differences, including after the accelerator amendment, the status synchronisation and the final low-severity pass; no code block changed in that last pass, so the 26 examples were not rebuilt again. After the consistency pass, `gofmt -l src/interop/operator_matrix.go` was empty, `go test ./src/interop` and `go vet ./src/interop` exited 0, and repository-wide `go test ./...` and `go vet ./...` also exited 0. Race and cross-builds were not run for this comment-and-documentation change. No commit was created.
- Status: completed
