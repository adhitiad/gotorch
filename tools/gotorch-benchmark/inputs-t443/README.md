# GoTorch TASK_44 T44.3 real-model inference artifacts

Raw evidence for T44.3 (SmolLM2-135M lanes). Methodology, gates, tables and
caveats are in `docs/internal/audit/TASK_44_PERFORMANCE_T44.3.md`.
Environment, pins and exact commands are in `environment.txt`.

| File | Meaning |
|---|---|
| `go-fullforward-1t-run{1,2}.log` | Go pinned full-forward timing test (`TestSmolLM2PinnedInferenceTimingT37`), `GOMAXPROCS=1`, two processes |
| `go-incremental-1t-run{1,2}.log` | Go pinned incremental-KV timing test (`TestSmolLM2PinnedIncrementalTimingT44`), parity-gated, two processes |
| `pytorch-fullforward-1t.{log,json}` | Retained PyTorch full-forward harness, `--threads 1` |
| `pytorch-incremental-1t.{log,json}` | New PyTorch incremental-KV harness (`smollm2_incremental_benchmark.py`), `--threads 1` |
| `rss-{go,pytorch}-{fullforward,incremental}-1t-run*.json` | External peak-RSS sampler verdicts (same script/interval for Go and PyTorch processes) |
| `gguf-inventory.txt` | Tensor/metadata inventory of the pinned community GGUF file |
| `gguf-tied-rejection.log` | Characterization test log: Go GGUF loader rejects the tied-embedding file (Lane C unsupported) |

Historical TASK_37/TASK_43 artifacts were not modified.
