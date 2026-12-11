# GoTorch benchmark raw artifacts (retained inputs)

Part of GoTorch TASK_37 T37.2. The files under `inputs/` are raw outputs
of the retained TASK_12 collector (`.github/scripts/collect-benchmarks.ps1`,
schema `gotorch-benchmark/1`) plus the extra Go benchmark invocations the
collector's default name filter does not cover (relu, reduction,
comparative matmul n=256, MLP recipe train, and the env-gated pinned
SmolLM2 inference timing test from TASK_37).

They are retained verbatim so the T37.2 audit tables can be regenerated
and inspected. Recorded environment for the T37.2 series: Windows AMD64,
Ryzen 5 5600G, Go 1.27.4, `GOAMD64=v1`, `CGO_ENABLED=0`, no build tags,
head `c58eaf0` with `git_dirty=true` — therefore **interim dirty-tree**
measurements, not publishable clean baselines (see
`docs/internal/audit/TASK_37_PERFORMANCE_T37.2.md`).
