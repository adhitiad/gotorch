# Stress and Baseline Evidence

- **Task IDs:** P13-004, P13-005
- **Review date:** 2026-11-30
- **Reviewed tree:** local `main` working tree containing the uncommitted P13-001–P13-003 changes plus this work
- **Scope:** bounded stress and leak checks, benchmark collector, baseline publication workflows and public documentation
- **Public counterparts:** `docs/public/guides/STRESS_TESTING.md`, `docs/public/guides/PERFORMANCE_BASELINES.md`

## Result

Stress checks run with `GOTORCH_STRESS_ITERATIONS=20000` and passed for memory, scheduler and distributed packages. All post-operation invariants returned to their baseline: no active pool/arena buffers, matching submitted and completed scheduler tasks, no lingering worker goroutines after close, no goroutines left by the in-memory transport or canceled collectives, and empty collective bookkeeping maps.

A reproducible benchmark collector was added and run on the local Windows AMD64 host. The recorded summary is published in `docs/public/guides/PERFORMANCE_BASELINES.md`. Native workflow jobs will produce the Linux AMD64 and Linux ARM64 artifacts; no numbers for those targets are fabricated locally.

## Implementation

| Area | Files | Contract |
|---|---|---|
| Memory stress | `src/memory/stress_test.go` | Repeated pool allocate/retain/release and arena allocate/release/reset; active and cached state must return to a clean bound after close |
| Scheduler stress | `src/scheduler/stress_test.go` | Repeated bounded submit-and-wait cycles; accounting must match and goroutines must return after close |
| Distributed stress | `src/distributed/stress_test.go` | Concurrent send/receive/close, message codec churn and canceled collectives; all goroutines return and bookkeeping maps are empty |
| Collector | `.github/scripts/collect-benchmarks.ps1` | Records host metadata, runs selected Go benchmarks, writes `environment.txt`, `benchmark.txt` and a median `summary.md` |
| Automation | `.github/workflows/stress.yml`, `.github/workflows/benchmarks.yml` | Scheduled and manually dispatched native runs on Windows AMD64, Linux AMD64 and Linux ARM64 |
| Developer entry points | `Makefile` | `make stress` and `make bench-baseline` |

Stress files use `//go:build stress`, so ordinary `go test ./...` is unchanged. `GOTORCH_STRESS_ITERATIONS` defaults to `1000` when the tag is used without the variable. Each harness derives bounded cycles from that value; no test starts an unbounded goroutine or network listener.

## Verification evidence

Commands were run from the repository root on Windows AMD64 with Go 1.27.4.

- `gofmt -l .` — clean.
- `git diff --check` — no whitespace errors; CRLF normalization notices are expected on this checkout.
- `powershell -NoProfile -File .github/scripts/validate-docs.ps1` — passed, including with `docs/internal/` temporarily moved out of the tree.
- `go vet ./...` — passed.
- `go build ./...` — passed.
- `go test ./... -count=1` — passed for the root module, all `cmd/` packages and all `src/` packages.
- `go test -tags=stress -count=1 -timeout 30m ./src/memory ./src/scheduler ./src/distributed` with `GOTORCH_STRESS_ITERATIONS=20000` — passed (`memory 0.494s`, `scheduler 1.143s`, `distributed 0.812s`). An earlier 200-iteration smoke run also passed.
- `powershell -NoProfile -File .github/scripts/collect-benchmarks.ps1 -OutputDir <temp> -Benchtime 200ms -Count 5` — passed; 13 curated benchmarks were summarized from the raw output.
- Cross-builds passed with `GOOS=windows GOARCH=amd64`, `GOOS=linux GOARCH=amd64` and `GOOS=linux GOARCH=arm64`.
- `go test -race ./...` could not run locally because no C compiler is available for cgo (`gcc` missing from `PATH`). Linux race verification remains in the native CI workflow.

## Recorded baseline host

`go1.27.4 windows/amd64`, Microsoft Windows 10.0.28000, AMD Ryzen 5 5600G with Radeon Graphics, 12 logical processors, `GOAMD64=v1`, no `GOEXPERIMENT`, `CGO_ENABLED=0`. Collector settings: `200ms` per case, five samples. Full metadata and raw output are kept with the generated artifact and the summarized values are in the public baseline guide.

## Public API impact

No exported Go API changed. The new files are tests, scripts, workflows and documentation. `Makefile` gained two targets. Generated benchmark output is ignored at the repository root by `/benchmarks/`; workflow artifacts are uploaded from the runner.

## Limitations

- No commit or push was made; the working tree is the unit of review.
- Only Windows AMD64 was measured locally. Linux AMD64 and Linux ARM64 baselines depend on the scheduled workflow producing their artifacts.
- Benchmark durations are short and represent one host. The values are baselines for later comparison, not universal performance claims.
- The stress checks cover in-process resource ownership only. Multi-process transport and recovery remain deployment-level validation topics.
