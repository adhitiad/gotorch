# GoTorch TASK_44 T44.0 reproduction artifacts

These files are raw evidence for T44.0 only. They reproduce one retained
TASK_43 W1 workload (`elementwise-add-n65536`, 1-thread stratum) on the
audited commit, and record the runtime backend-selection snapshots used by
the audit. They are not a T44.1 comparison series.

Environment and exact commands are in `environment.txt`. The measured tree
was clean at `f49796ed4489beb3d671968bd07475d87ce1b9dd` (2026-12-14).

| File | Meaning |
|---|---|
| `go-w1-elementwise-add-n65536.txt` | Go benchmark output, `CGO_ENABLED=0`, `GOAMD64=v1`, no build tags, 200 ms x 5 |
| `pytorch-w1-elementwise-add-n65536.json` | PyTorch 2.15.0+cpu eager output, 1 thread, 5 samples, 0.2 s target per sample |
| `env-default.json` | `gotorch env` registered-backend snapshot, default build |
| `env-simd.json` | `gotorch env` snapshot with `GOEXPERIMENT=simd` |
| `dispatch-default.json` | `gotorch dispatch` selection for add/matmul/relu/sum, default build |
| `dispatch-simd.json` | Same probe with `GOEXPERIMENT=simd`; shows the SIMD subset and reference fallback |
| `dispatch-blas-tag.json` | Same probe with `-tags=gotorch_blas` and no library configured; no BLAS backend is registered |

The TASK_43 baselines quoted by the audit come from
`tools/gotorch-benchmark/inputs-t43/results.json` and
`tools/pytorch-benchmark/results-t43-1t.json`; those files were not modified.
