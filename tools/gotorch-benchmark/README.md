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

## Paired report (`pair-results.ps1`)

`pair-results.ps1` derives a paired Markdown table from retained raw
artifacts. It runs no benchmark and never fills a missing cell:

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File tools/gotorch-benchmark/pair-results.ps1 `
  -GoText tools/gotorch-benchmark/inputs-t49.14-20261218/go-1t.txt `
  -ExternalJson tools/gotorch-benchmark/inputs-t49.14-20261218/pytorch-eager-1t.json `
  -EnvironmentJson tools/gotorch-benchmark/inputs-t49.14-20261218/environment.json `
  -ExternalName pytorch-eager
```

- Pairing uses only the external harness's declared `go_equivalent`;
  renames need an explicit `-AliasJson` map, never name guessing.
- `-EnvironmentJson` rejects a pair when `gomaxprocs_go` and
  `threads_external` differ. With `-Strict`, exit codes follow the
  TASK_12 compare policy: 2 for a strata mismatch, 3 for CV above the
  threshold (inconclusive, not a hard failure), 0 otherwise.
- CV is recomputed from raw samples (population standard deviation /
  mean); p50/p95 use nearest-rank.
- Current series caveat: `matmul-n256` has no retained Go samples, and
  `mlp-forward-batch1` only pairs through the explicit alias
  `BenchmarkCPUModelLevel/mlp-small/batch=1/mixed -> BenchmarkCPUNeuralNetwork`.
