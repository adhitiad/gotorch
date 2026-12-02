# AGENTS.md — GoTorch Project Instructions

These instructions are the repository-wide contract for every human or coding agent working in GoTorch. Read this file first, then read the canonical checklists (`docs/internal/planning/TASK.md` and `docs/internal/planning/TASK_**.md`) before selecting or implementing a task. More-specific nested `AGENTS.md` files may add rules but must not weaken these instructions.

## 1. Project identity and architecture

- GoTorch is a Go-native **full deep-learning and numerical-computing framework**: tensors, autograd, neural networks, optimizers, data, CPU compute, compiler, training, inference, quantization, model interoperability and distributed compute.
- Module: `github.com/adhitiad/gotorch`; Go version is declared in `go.mod` (currently `go 1.27.4`).
- **Hybrid CPU:** Pure Go is the correctness/portability reference. SIMD and BLAS/LAPACK are optional optimized paths.
- **Distributed by design:** distributed contracts are first-class; ordinary local operations must not incur network overhead.
- Platforms: **Windows AMD64 primary**; Linux AMD64 and Linux ARM64 compatibility.
- No mandatory GPU/CUDA/DirectML/CGo/vendor SDK in core.
- Do not claim a capability is implemented merely because an interface, package, config entry or document exists. For implementation status, use `docs/internal/planning/TASK.md` and `docs/internal/planning/TASK_**.md` as canonical sources.

## 2. Canonical task and instruction sources

For agent-specific discovery paths and first-run setup, see the local maintainer setup notes.

Read in this order:

1. `AGENTS.md` (this file).
2. `docs/internal/planning/TASK.md` — canonical phase/task checklist with task IDs, dependencies, checklists and acceptance criteria (P0–P17).
3. `docs/internal/planning/TASK_**.md` — canonical detailed engineering checklist for cross-subsystem and subsystem gap closure. Items here are canonical technical gaps; when an item maps to a `TASK.md` task ID, record that mapping and keep statuses consistent.
4. The relevant published documents under `docs/public/` and `docs/README.md`.
5. Relevant `.agent/rules/*.md`.
6. The matching portable skill under `.agents/skills/<skill>/SKILL.md`.
7. Related workflows/templates under `.agent/`.

Do not create a competing roadmap or maintain duplicate task statuses outside `TASK.md` and `TASK_**.md`. When scope/status changes, update the relevant canonical checklist(s) in the same change. `docs/internal/process/off-task.md` records work that has no task ID in `TASK.md` and no applicable item in `TASK_**.md`; it is an event log, not a roadmap and never carries task status.

## 3. Repository layout — mandatory

- `src/<package>/`: all reusable Go framework implementation packages and their `*_test.go` files. New core packages must live under `src/`.
- Package import paths therefore start with `github.com/adhitiad/gotorch/src/...`.
- `cmd/<name>/main.go`: executable entry points and `package main` programs.
- `app/<name>/`: application composition roots, service wiring, external adapters and app-specific orchestration.
- Root `gotorch.go` and `gotorch_test.go`: the deliberately small public root-package facade retained for compatibility with imports of `github.com/adhitiad/gotorch`. Do not put framework internals here.
- `docs/public/`: published API references, guides, usage guides and decisions. Maintainer records are kept locally and are not part of the published tree.
- `go.mod`, `AGENTS.md`, documentation, community policies, CI and repository metadata stay at their current repository-level locations.
- Do not create empty future-phase directories. Create a package when a real implementation task owns it.
- Go test fixtures belong in the relevant package's `testdata/` directory.

The repository layout and task plan are described in the canonical checklists (`docs/internal/planning/TASK.md` and `docs/internal/planning/TASK_**.md`).

## 4. Task execution protocol

- Before starting work, classify it: **TASK.md** (canonical task ID Pxx-yyy), **TASK_**.md** (canonical detailed engineering item), or **off-task** (neither). If it maps to TASK.md, prefer the TASK.md ID; if it only maps to TASK_**, track it in TASK_**; if neither, log as off-task.
- Select one unchecked task/item from `TASK.md` or `TASK_**.md`; verify dependencies first.
- Check existing issues and repository state before changing files. Do not duplicate another agent's active task.
- Do not run `git commit` or `git push` until the repository owner explicitly instructs it in the current conversation. Prepare and verify changes locally first.
- When instructed, commit and push only to `main`. Do not commit or push to `adhitiad_gpt`, feature branches or any other branch.
- Never force-push, rewrite history or overwrite other agent work.
- Keep changes scoped to the selected task/item. State public API, numerical, memory, concurrency, portability and security impacts.
- Update tests, published documentation and the relevant canonical checklist(s) with implementation changes.
- Mark the matching checkbox in `TASK.md` and/or `TASK_**.md` complete in the same change, and only after the relevant implementation and verification pass. An in-progress task remains unchecked.
- If completed work does not map to any task ID in `TASK.md` or any applicable item in `TASK_**.md`, record it in `docs/internal/process/off-task.md` with scope, files, verification and status. Never invent task IDs or duplicate task status there.
- When reporting, state classification: `Kanonik TASK.md: ... / TASK_**.md: ... / Off-task: ...`.
- Report exact paths, commit, commands, results, limitations and next unblocked task/item.

### Language policy

- All agent-authored prose outside `.md` files must be written in Indonesian: chat replies, commit messages, pull-request and issue text, review comments and code comments.
- Go identifiers, public API names, package names, error strings and other program-facing text remain in English for compatibility.
- `.md` files are exempt and may remain in English.

## 5. Engineering constraints

- Keep public APIs small, typed, explicit and documented. Avoid unnecessary exported internals and premature abstractions.
- Validate dimensions, strides, offsets, allocation sizes and all multiplication/addition overflow before allocation or slicing.
- Define dtype, layout, shape, aliasing, mutability, ownership, lifetime and concurrency semantics explicitly.
- Every supported core operation must have a Pure Go reference implementation. Optimized kernels must be differentially tested against it.
- Detect CPU features safely at runtime; never assume a host's SIMD support.
- Bound goroutines, queues and memory. No goroutine-per-element or unbounded task fan-out.
- Coordinate Go worker parallelism with BLAS threads. Never silently mutate process-wide `GOMAXPROCS`.
- Honor `context.Context` cancellation at safe boundaries.
- Distributed operations must define run/rank/world identity, collective ordering, deadlines, bounded payloads, retry/idempotency and failure/recovery semantics.
- Authenticate remote worker control paths. Treat model files, checkpoints, datasets, graphs and remote messages as untrusted data.
- Errors must preserve context and support `errors.Is`/`errors.As`. Do not panic for ordinary invalid user input.
- Keep source files under 395 lines where practical; exceed only with a clear reason recorded in review.

## 6. Verification commands

Run focused tests while iterating; run all relevant checks before reporting completion.

```bash
gofmt -w .
go test ./...
go test -race ./...           # concurrency-sensitive; CI runs race on Linux only
go vet ./...
go test -bench=. -benchmem ./...
GOOS=windows GOARCH=amd64 go build ./...
GOOS=linux GOARCH=amd64 go build ./...
GOOS=linux GOARCH=arm64 go build ./...
```

- `Makefile` wrappers: `make fmt|test|race|vet|check|bench` (`check=test+vet`).
- No `golangci-lint`, typecheck, or codegen config is present; do not invent them.
- CI (`.github/workflows/ci.yml`) is the native verification source of truth: Windows AMD64, Linux AMD64, Linux ARM64 (`ubuntu-24.04-arm`), Go `1.27.x`; runs `go test ./...`, `go vet ./...`, and `go test -race ./...` on Linux. Agent push branch: `main` only. Local cross-builds do not replace native CI.

## 7. Definition of done

A task/item is not done because code compiles once. Implementation, tests, docs, API impact, platform compatibility and exact verification evidence must be accounted for. Report checks not run. A task/item is complete only when its checkboxes and exit gates in the relevant canonical checklist (`TASK.md` and/or `TASK_**.md`) have been reviewed and satisfied.
