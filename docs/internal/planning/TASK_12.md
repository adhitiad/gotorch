# TASK 12 — Competitive Benchmark & Performance Validation

> **Status:** Complete — T12.0–T12.7 done (see [TASK_12_AUDIT_T12.0.md](../audit/TASK_12_AUDIT_T12.0.md) through [TASK_12_AUDIT_T12.7.md](../audit/TASK_12_AUDIT_T12.7.md)); Definition of Done addressed in the T12.7 audit. Ongoing: scheduled baselines and regression compare per T12.6 policy.
> **Target branch:** `main`
> **Related published contracts:** `docs/public/guides/PERFORMANCE_BASELINES.md`, `TESTING_BENCHMARKS.md`, `CPU_COMPUTE.md`, `ACCELERATOR_EVIDENCE.md`, `COMPILER.md`
> **Dependencies:** TASK_4–TASK_11 for representative correctness and workflows.

## 1. Objective

Create a fair, reproducible benchmark program that measures GoTorch against its own reference baseline and relevant external frameworks, especially PyTorch eager and `torch.compile`. Benchmarks must explain where GoTorch is faster, slower, more memory-efficient, or less mature. They must not turn one microbenchmark into a broad framework superiority claim.

The main branch already has CPU performance baselines, a collector that records environment metadata and profiles, scheduled platform artifacts, and separate accelerator reference evidence. TASK_12 extends this methodology to full model and workflow benchmarks.

## 2. Benchmark policy

- Correctness/parity is a prerequisite for performance comparison.
- Compare identical hardware, OS, model, weights, data, precision, batch/sequence sizes, warm-up, and thread policy wherever possible.
- Compare GoTorch Pure Go, SIMD, and OpenBLAS paths separately; do not mix configuration flags.
- Compare PyTorch eager and `torch.compile` separately. Report compile time and warm-up overhead.
- Rust frameworks such as Burn/Candle may be optional comparative references, but they do not replace PyTorch as the primary baseline.
- Python/third-party runtimes may be used only in isolated benchmark harnesses; they must not become GoTorch core dependencies.
- Publish raw data, scripts, versions, hardware metadata, and known limitations.

## 3. Work breakdown

### T12.0 — Benchmark audit and reproducibility

- [x] Audit current benchmark packages, scheduled collector, CPU baselines, profiler, and accelerator evidence.
- [x] Define benchmark naming, fixture lifecycle, warm-up, repetitions, statistics, and machine metadata.
- [x] Ensure fixture construction and model loading costs are measured separately from timed steady-state operations.
- [x] Record raw benchmark output and profiling artifacts.
- [x] Define result schema/version for historical comparison.
- [x] Add reproducibility instructions for Windows AMD64, Linux AMD64, and Linux ARM64.

**Acceptance:** a benchmark can be reproduced on a compatible runner with the same method and produces an environment-tagged artifact.

### T12.1 — Tensor and CPU kernel microbenchmarks

- [x] Benchmark elementwise, reductions, matmul, transpose, copy, layout conversion, and allocations.
- [x] Compare Pure Go, SIMD experiment, and OpenBLAS only on matching operations.
- [x] Measure allocations/op, bytes/op, throughput, scaling, cache effects, and input-size thresholds.
- [x] Separate kernel-only time from full dispatch/staging/CGo call cost.
- [x] Add correctness verification before timing.

**Acceptance:** each result records exact operation support, dtype, layout, size, backend, and configuration.

### T12.2 — Compiler and execution benchmarks

- [x] Measure graph construction, inference, validation, pass pipeline, execution-plan creation, memory planning, cache hit/miss, compile time, cold-start, and steady-state execution.
- [x] Compare no-opt/reference and optimized graphs.
- [x] Measure fusion benefit and overhead for different graph sizes.
- [x] Record memory peak, allocation count, kernel dispatch, and worker scaling.
- [x] Include TASK_5 supported workload corpus.

**Acceptance:** optimization benefit is reported after compile overhead and correctness are accounted for.

### T12.3 — Training benchmarks

- [x] Benchmark training step, epoch, time-to-target-metric, samples/tokens per second, memory, and checkpoint overhead.
- [x] Use identical model weights, initialization, dataset split, batch size, precision, optimizer, and seeds.
- [x] Measure data wait and compute separately.
- [x] Compare single-process and distributed runs with communication overhead.
- [x] Include convergence/quality metrics, not throughput alone.

**Acceptance:** training speed comparison is valid only when model quality and convergence are equivalent within declared tolerance.

### T12.4 — LLM and multimodal inference benchmarks

- [x] Benchmark model load, prefill, decode, time-to-first-token, tokens/sec, latency percentiles, peak RAM/VRAM, and batch throughput.
- [x] Include prompt lengths, generation lengths, concurrency, KV-cache settings, and quantization settings.
- [x] Compare quality/perplexity or task metrics when precision/quantization differs.
- [x] Benchmark image/audio/video preprocessing separately from model execution.
- [x] Use only model artifacts that are supported and reproducible.

**Acceptance:** serving results include load/preprocess/runtime/queue breakdowns and quality/precision annotations.

### T12.5 — External framework comparison

- [x] Build isolated reference harness for PyTorch eager and `torch.compile` versions.
- [x] Pin PyTorch, CUDA/CPU libraries, drivers, Python dependencies, and model revisions.
- [x] Use equivalent operator/model implementations, not dissimilar workloads.
- [x] Record compile and warm-up cost, and separate CPU/GPU tests.
- [x] Optionally include Burn/Candle as Rust comparison without implying GoTorch is a Rust framework.
- [x] Publish failed/unsupported cases, not only successful fast cases.
- [x] Review licenses and avoid bundling external benchmark frameworks in GoTorch core.

**Acceptance:** no public comparative chart is published unless scripts, configs, raw data, and correctness checks are available.

### T12.6 — Performance regression policy

- [x] Establish target-specific baseline and variance bands.
- [x] Use stable benchmark runners/artifacts.
- [x] Separate hard correctness gates from noisy performance signals.
- [x] Alert on material regressions with raw artifact links.
- [x] Track allocations and memory regressions in addition to wall time.
- [x] Keep a record of tuning changes and their trade-offs.

**Acceptance:** regressions are traceable and gates do not fail unpredictably due to noisy hosts.

### T12.7 — Reporting and public evidence

- [x] Publish benchmark methodology and exact support matrix.
- [x] Include environment, versions, device, driver, threads, dtype, precision, batch, sequence length, and build flags.
- [x] Generate Markdown and machine-readable JSON reports.
- [x] Distinguish measured facts, projections, unsupported configurations, and estimates.
- [x] Update performance claims in README/docs only from reviewed reports.

**Acceptance:** reports can be regenerated from raw data and contain no unsupported framework-level superiority claims.

## 4. Dependencies and mapping

TASK_12 consumes verified operator/model workflows from TASK_4–TASK_11. It feeds TASK_13 release gates and engineering prioritization.

## 5. Definition of Done

- [x] Stable benchmark suite covers tensor, CPU, compiler, training, inference, LLM, data, and distributed paths where implemented.
- [x] External comparison uses identical workloads and pinned environments.
- [x] Correctness and model-quality checks precede performance claims.
- [x] Raw data, scripts, metadata, and results are retained.
- [x] Regression policy is reproducible and target-specific.
- [x] README and published performance statements are evidence-backed.

## 6. Progress

| Area                  | Main baseline                           | Required gap closure                    |
| --------------------- | --------------------------------------- | --------------------------------------- |
| CPU baselines         | Existing target-tagged measurements     | Extend workloads and kernel comparisons |
| Compile benchmarks    | Existing compile/execution measurements | Full optimized-vs-reference graph tests |
| Model/training        | Partial benchmark coverage              | Time-to-quality and end-to-end runs     |
| LLM serving           | Not broad enough                        | Prefill/decode/TTFT/concurrency matrix  |
| Distributed           | Contract/control-plane data             | Real multi-process/multi-host scaling   |
| PyTorch comparison    | Not assumed complete                    | Isolated, fair eager/compile harness    |
| Regression automation | Scheduled baseline collector            | Threshold, artifact, reporting workflow |

**Guardrail:** benchmark numbers are observations on a specific host, not universal speed guarantees or proof that GoTorch is better than PyTorch as a whole.
