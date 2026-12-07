# PyTorch comparison harness (TASK_12 / T12.5)

Isolated, optional benchmark harness that measures selected GoTorch
benchmark shapes/dtypes in PyTorch eager and `torch.compile` modes on
CPU. It exists only for fair, reproducible comparison: the Go module
never imports it, CI never runs it, and no GoTorch core dependency is
added by it.

## Isolation and licensing

- PyTorch is a runtime-only, locally installed dependency. It is not
  vendored, bundled, or redistributed by this repository; install it
  yourself (see pinning below) under its own license (BSD-style,
  see the installed package's LICENSE). Only the harness glue script
  in this directory is part of this repository.
- The harness lives outside the Go module (`tools/` contains no Go
  packages), so `go build ./...` / `go test ./...` are unaffected.

## Pinned environment (recorded reference run)

- Python 3.14.5 (Windows `py` launcher; use `python3` elsewhere)
- PyTorch 2.12.0+cpu (CPU wheel; CUDA unavailable on the reference host)
- Pin file: `requirements.txt` in this directory
- Host: Windows AMD64 reference host (see the audit document for the
  recorded run), `torch.set_num_threads(1)`

Every results JSON records the actual environment again
(python/torch versions, OS, machine, logical CPUs, thread counts,
CUDA availability), so a run on a different environment is
self-describing and must not be mixed with the reference series.

## Run

```powershell
py -m venv .venv
.venv\Scripts\python -m pip install -r requirements.txt
.venv\Scripts\python pytorch_benchmark.py --output results.json
```

(Linux/macOS: replace `py` / `.venv\Scripts\python` with `python3` /
`.venv/bin/python`.)

Options: `--modes eager,compile`, `--workloads all|name1,name2`,
`--threads N`, `--samples N`, `--target-seconds S`.

## Method

- Correctness is verified before timing per workload (exact math for
  elementwise/reduction/matmul/MLP against float64 references;
  finite/shape checks for the decoder workload, whose equivalence is
  shape-equivalent-approximate and labeled as such in the output).
- Eager: 10 warm-up iterations, then `--samples` samples; each sample
  adaptively batches repetitions toward `--target-seconds`.
- Compile: first-call wall time is recorded as `compile_time_s`
  (compilation plus one execution), then warm-up and steady-state
  samples as above. Compile/warm-up overhead is therefore reported
  separately from steady-state, never amortized silently.
- Failed or unsupported workloads (including compile failures) are
  recorded with `"status": "failed"` and the error text; the run
  continues. Published comparisons must include failed cases.

## Interpretation limits

- CPU only on the reference host. No GPU claim is made or implied.
- PyTorch CPU matmul calls vendor BLAS (oneDNN/MKL/OpenBLAS builds);
  the like-for-like GoTorch comparisons are its SIMD and OpenBLAS
  paths, not the scalar Pure Go reference. Elementwise/reduction
  comparisons against the Pure Go reference quantify the current
  storage-contract cost, not a framework verdict.
- Go paired numbers come from the Go benchmark series named in each
  result's `go_equivalent` field, measured on the same host in the
  same session; see the T12.5 audit document for the table and its
  caveats. One microbenchmark never becomes a framework superiority
  claim.
- Thread counts are pinned (default 1) because Go kernel benchmarks
  default to a single reference worker for these shapes; the harness
  records the effective thread counts in every output.
