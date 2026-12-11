# Candle CPU benchmark harness (isolated)

Part of GoTorch TASK_37 T37.2. Standalone Cargo project; **not** part of
the Go module and never built by Go CI. Candle is runtime-only here
(MIT/Apache-2.0; not vendored — dependencies resolve from crates.io into
the local Cargo cache and are pinned by the retained `Cargo.lock`).

## Pinning

- `candle-core = "=0.11.1"`, CPU device, release profile `opt-level = 3`.
- Thread stratum is chosen with `RAYON_NUM_THREADS` before launching and
  recorded in the results JSON.

## Run

```bash
cargo build --release --manifest-path tools/candle-benchmark/Cargo.toml
RAYON_NUM_THREADS=1 tools/candle-benchmark/target/release/gotorch-candle-benchmark tools/candle-benchmark/results-t37-1t.json
```

Workloads mirror `tools/pytorch-benchmark/pytorch_benchmark.py` shapes and
the Go benchmark pattern (seed + ((i % 31) - 15) / 32, float32), with
correctness verified against an f64 reference before timing. Output
schema: `candle-benchmark/1` (per-framework isolated harness, following
the `pytorch-benchmark/1` precedent).
