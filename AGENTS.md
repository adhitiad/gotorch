# AGENTS.md — GoTorch Project Instructions

Repository-wide contract for humans and coding agents. Read this first, then the canonical checklists before selecting or implementing work. More-specific nested `AGENTS.md` files may add rules but must not weaken these.

## 1. Project identity

- GoTorch is a Go-native full deep-learning/numerical-computing framework: tensors, autograd, NN, optimizers, data, CPU compute, compiler, training, inference, quantization, interop, distributed compute.
- Module: `github.com/adhitiad/gotorch`; Go version is in `go.mod` (`go 1.27.4`). Root `gotorch.go`/`gotorch_test.go` are a small compatibility facade for `github.com/adhitiad/gotorch`; do not put framework internals there.
- **Hybrid CPU:** Pure Go is the correctness/portability reference. SIMD and BLAS/LAPACK are optional optimized paths; optimized kernels must be differentially tested against Pure Go.
- **Distributed by design:** distributed contracts are first-class; ordinary local operations must not incur network overhead.
- Platforms: **Windows AMD64 primary**; Linux AMD64 and Linux ARM64 compatibility.
- No mandatory GPU/CUDA/DirectML/CGo/vendor SDK in core. Do not claim a capability is implemented because an interface, package, config, mock, reference kernel, or doc exists. Status comes from `docs/internal/planning/TASK.md`, `TASK_14.md`–`TASK_24.md`, `TASK_25.md`, and the post-T25 gap-closure workstreams `TASK_26.md`–`TASK_47.md`, backed by code/tests/evidence.

## 2. Canonical sources (read in order)

1. `AGENTS.md`
2. **All `.agent/rules/*.md` — mandatory before executing any task.** These are binding engineering rules; do not skip them.
3. `docs/internal/planning/TASK.md` — canonical implementation-phase checklist (P0–P28), dependencies, acceptance criteria, and the P18–P28 crosswalk.
4. `docs/internal/planning/TASK_14.md`–`TASK_24.md` — detailed engineering workstreams mapped one-to-one to P18–P28. Keep phase checklists, workstream status headers, subtask checklists, and evidence aligned.
5. `docs/internal/planning/TASK_25.md` — canonical release-stabilization and repository-consistency checklist (T25.0–T25.8).
6. `docs/internal/planning/TASK_26.md`–`TASK_48.md` — canonical post-T25 engineering and Go-native AI workstreams (module version integrity, numerical/autograd conformance, CPU optimization, compiler integration, LLM inference, multi-host qualification, checkpoint/model interoperability, competitive validation and optimized CPU-backend qualification).
7. `docs/internal/planning/RELEASE_CHECKPOINTS.md` — canonical proposed version-to-workstream map for TASK_3–TASK_48; it does not override task completion status or release metadata.
8. Relevant docs under `docs/public/` and `docs/README.md`.
9. Matching `.agents/skills/<skill>/SKILL.md`, and `.agent/workflows|templates` as needed.

**TASK_38–TASK_47 and TASK_32/TASK_45–TASK_47 pickup:** TASK_38 T38.0–T38.5 is complete: artifact identity, adapter lifecycle, canonical model/tensor metadata, per-adapter security/resource budgets, reusable conformance (`runArtifactAdapterConformance` in `src/interop/artifact_conformance_test.go`) and thin built-in SafeTensors/GGUF/native/ONNX adapters are in `src/interop`; use `ArtifactAdapterRegistry.Statuses()` for normalized adapter status/evidence instead of inferring support from registration alone. Continue `docs/internal/planning/TASK_32.md` T32.1 using that contract. T32.0 is complete. Read `docs/internal/audit/TASK_32_AUDIT_T32.0.md`, `docs/internal/planning/COMPETITIVE_TARGETS.md` and `docs/internal/planning/RELEASE_CHECKPOINTS.md` first. TASK_39–TASK_43 extend storage, safe checkpoint conversion, quantization, graph exchange and conformance; reuse existing packages and avoid duplicate loaders. TASK_44 (cross-release CPU/backend and performance-qualification) has T44.0–T44.4 complete with clean-tree native CI green at `4372b78` (see TASK.md §3.2); T44.5/T44.6 remain: reuse TASK_12/TASK_28/TASK_37/TASK_43, measure Pure Go/SIMD/OpenBLAS separately, and do not duplicate tensor-memory or incremental-KV ownership. TASK_45 modernizes only the existing documentation MCP server; TASK_46 is a downstream, default-off, allowlisted runtime integration with strict budgets and no arbitrary shell/filesystem/model mutation tools; TASK_47 reuses completed TASK_21 telemetry contracts for read-only MCP monitoring and must not create a duplicate observability stack. TASK_48 is drafted as the proposed PyTorch-parity follow-up to TASK_44 (see TASK_48.md); do not start its implementation until the owner approves the scope, and do not create further placeholder task numbers without a distinct, source-backed problem and acceptance boundary. Keep implementation checklists unchecked until code, tests, docs and acceptance evidence pass. Do not change version files or publish a release as part of this backlog.

Do not create competing roadmaps or duplicate task statuses. `TASK.md` owns P0–P28 phase status and indexes canonical workstreams; `TASK_14.md`–`TASK_24.md` own their mapped detailed workstream status; `TASK_25.md` owns release-stabilization status; `TASK_26.md`–`TASK_47.md` own the post-T25 engineering gap-closure, universal model-interoperability, performance-qualification and MCP-integration workstreams. `RELEASE_CHECKPOINTS.md` owns only the proposed version-to-workstream map; it never overrides source-backed status in TASK.md or the detailed task files. README files are summaries and links only. `docs/internal/process/off-task.md` is an event log for work with no applicable canonical task ID; never a roadmap and never invent task IDs/status there.

## 3. Layout and boundaries

- `src/<package>/`: reusable Go framework packages and `*_test.go`; import paths are `github.com/adhitiad/gotorch/src/...`. New core packages live under `src/`.
- `cmd/<name>/main.go`: `package main` executables only. Current cmds: `dpo`, `examples`, `gotorch`, `inference`, `lora`, `sft`.
- `app/<name>/`: app composition/adapters/wiring; keep out of reusable packages.
- `docs/public/`: published docs. `docs/internal/`: maintainer planning/process/audit records, versioned in this repository on purpose (see `docs/internal/process/documentation-policy.md`); do not copy internal maintainer notes into `docs/public/`.
- `go.mod`, `AGENTS.md`, docs, CI, governance metadata stay at repo-level locations. Do not create empty future-phase dirs; create packages when a real task owns them. Test fixtures go in package `testdata/`.

## 4. Task execution protocol

- Classify before work: **TASK.md** (Pxx-yyy), **TASK_**.md** (canonical detailed item), or **off-task**. Prefer TASK.md ID when mapped; report `Kanonik TASK.md: ... / TASK_**.md: ... / Off-task: ...`.
- Select one unchecked task/item; verify dependencies and existing issues/state before changing files. Do not duplicate another agent's active task.
- **No git commit/push unless the repository owner explicitly instructs it in the current conversation.** When instructed, follow the owner-specified branch/workstream. Default repo policy is push only to `main`; never force-push/rewrite history/overwrite other work. If an activated workstream (e.g. TASK_3 production readiness) specifies an execution branch such as `adhitiad_gpt`, follow that owner-activated constraint and do not change `main` directly; sync to `main` only after review, green CI, and diff verification.
- Keep changes scoped. State public API, numerical, memory, concurrency, portability, and security impacts. Update tests, published docs, and canonical checklist(s) in the same change.
- Mark checkbox complete only after implementation and relevant verification pass; in-progress remains unchecked. Off-task completed work goes to `docs/internal/process/off-task.md` with scope, files, verification, status.
- **Production-readiness rules (honor when active):** no fake implementation claims (interface/stub/mock/reference kernel/capability declaration != hardware/distributed production); no silent regressions; explicit, inspectable backend/fallback selection; reproducible benchmarks/tests with Go/OS/arch/CPU/backend/thread config recorded; cross-platform minimum Linux AMD64, Linux ARM64, Windows AMD64 for relevant CPU paths; build success alone is not done; changes incremental.

### Language policy

- Agent-authored prose outside `.md` files must be Indonesian: chat replies, commit messages, PR/issue text, review comments, code comments.
- Go identifiers, public API names, package names, error strings, and program-facing text remain English for compatibility. `.md` files may remain English.

## 5. Engineering constraints

- Keep public APIs small, typed, explicit, documented. Avoid unnecessary exported internals/premature abstractions.
- Validate dimensions, strides, offsets, allocation sizes, and mul/add overflow before allocation/slicing. Treat model files, checkpoints, datasets, graphs, and remote messages as untrusted data.
- Define dtype, layout, shape, aliasing, mutability, ownership, lifetime, concurrency semantics explicitly. Failed operations must not expose partially committed tensor/gradient/model/checkpoint state.
- Every tensor-returning API must declare its ownership class explicitly — owned (caller drops via `Close`), borrowed (caller must never close; lifetime bound by the owner), transferred (ownership moves; receiver drops, including on error unless documented otherwise), or retained-shared (refcounted; each holder drops its own retain) — plus who drops, when, and the lifetime bound. Borrowed tensors must never be retained beyond the owner's lifetime, stored into longer-lived state without an explicit retain/transfer, or closed by the borrower. Buffer reuse requires the previous lifetime to have ended for every consumer (including asynchronous/device work). See `.agent/rules/02-tensor-memory.md`.
- Every supported core operation needs a Pure Go reference implementation. Detect CPU features safely at runtime; never assume host SIMD.
- Bound goroutines, queues, memory; no goroutine-per-element/unbounded fan-out. Coordinate Go workers with BLAS threads; never silently mutate process-wide `GOMAXPROCS`. Honor `context.Context` cancellation at safe boundaries.
- Distributed ops define run/rank/world identity, collective ordering, deadlines, bounded payloads, retry/idempotency, failure/recovery semantics. Authenticate remote worker control paths.
- Errors preserve context and support `errors.Is`/`errors.As`. Do not panic for ordinary invalid user input.
- Keep source files under 395 lines where practical; exceed only with clear reason recorded in review.

## 6. Verification commands

Run focused checks while iterating; run all relevant checks before reporting completion. Report checks not run.

```bash
gofmt -w .
go test ./...
go test -race ./...                  # concurrency-sensitive; CI runs race on Linux only
go vet ./...
go test -bench=. -benchmem ./...
GOOS=windows GOARCH=amd64 go build ./...
GOOS=linux GOARCH=amd64 go build ./...
GOOS=linux GOARCH=arm64 go build ./...
```

- `Makefile`: `make fmt|test|race|vet|check|bench|stress|examples|docs-check|supply-chain-check|release-verify` (`check=test+vet`; Makefile uses `pwsh` scripts for release/docs/supply-chain/stress).
- Build tags / CI matrix: optional OpenBLAS uses `-tags=gotorch_blas` (CI also verifies with `CGO_ENABLED=0`); SIMD job uses `GOEXPERIMENT=simd`; accelerator contract tests use `-tags gotorch_tpu|gotorch_npu|gotorch_gpu` on `./src/tpu|npu|gpu`. No `golangci-lint`/typecheck/codegen config; do not invent.
- CI (`.github/workflows/ci.yml`) is native verification source of truth: Windows AMD64, Linux AMD64, Linux ARM64 (`ubuntu-24.04-arm`), Go `1.27.x`; runs fmt check, tests, examples, vet, blas tag checks, Linux race, simd job, accel-contract job, openblas bench. Local cross-builds do not replace native CI.

## 7. Definition of done

Not done because it compiles once. Account for implementation, tests, docs, API impact, platform compatibility, and exact verification evidence. Complete only when relevant checkboxes and exit gates in canonical `TASK.md` and/or `TASK_**.md` are satisfied/reviewed.