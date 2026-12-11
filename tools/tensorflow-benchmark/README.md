# TensorFlow CPU benchmark harness (isolated)

Part of GoTorch TASK_37 T37.2. This directory is **not** part of the Go
module: Go code never imports it and CI never runs it. TensorFlow is a
runtime-only, locally installed dependency (Apache-2.0; not vendored or
redistributed — only this harness glue code lives in the repo).

## Pinning

- Python 3.14.5, `tensorflow==2.22.0` (CPU wheel), recorded per run in the
  results JSON `environment` block.
- Measured host for T37.2: Windows AMD64, Ryzen 5 5600G (see the audit
  record `docs/internal/audit/TASK_37_PERFORMANCE_T37.2.md`).

## Run

```bash
py -m venv <venv>            # isolated; do not install into the Go environment
<venv>/Scripts/python.exe -m pip install -r tools/tensorflow-benchmark/requirements.txt
<venv>/Scripts/python.exe tools/tensorflow-benchmark/tf_benchmark.py \
    --output tools/tensorflow-benchmark/results.json --threads 1
```

Workloads mirror `tools/pytorch-benchmark/pytorch_benchmark.py` shapes and
the Go benchmark pattern (seed + ((i % 31) - 15) / 32, float32), plus one
spec-matched MLP training step. Correctness is verified against a NumPy
float64 reference before timing. Modes: `eager` and `graph`
(`tf.function` tracing time recorded separately as `compile_time_s`).
Failed workloads are recorded with status `failed`, never hidden.
