# Burn CPU benchmark harness (isolated)

Part of GoTorch TASK_37 T37.2. Standalone Cargo project; **not** part of
the Go module and never built by Go CI. Burn is runtime-only here
(MIT/Apache-2.0; not vendored — dependencies resolve from crates.io into
the local Cargo cache and are pinned by the retained `Cargo.lock`).

## Pinning

- `burn = "=0.19.0"` with feature `ndarray` (NdArray CPU backend). The
  0.22 line removed the `burn::backend::ndarray` public path and changed
  the tensor constructor API; 0.19.x is pinned deliberately (resolves to
  burn-tensor 0.19.1 — recorded in `Cargo.lock`).
- Thread stratum uses `RAYON_NUM_THREADS` before launching and is
  recorded in the results JSON.

## Run

```bash
cargo build --release --manifest-path tools/burn-benchmark/Cargo.toml
RAYON_NUM_THREADS=1 tools/burn-benchmark/target/release/gotorch-burn-benchmark tools/burn-benchmark/results-t37-1t.json
```

Workloads mirror `tools/pytorch-benchmark/pytorch_benchmark.py` shapes and
the Go benchmark pattern (seed + ((i % 31) - 15) / 32, float32), with
correctness verified against an f64 reference before timing. Output
schema: `burn-benchmark/1` (per-framework isolated harness, following
the `pytorch-benchmark/1` precedent).
