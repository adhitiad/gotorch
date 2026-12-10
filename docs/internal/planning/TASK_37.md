# TASK 37 — End-to-End Integration, Competitive Validation & v1.1.0 Readiness

> **Status:** Planned — specification only; no implementation or qualification is claimed.
> **Target branch:** `main` (subject to the repository's current branch and review policy).
> **Stable baseline:** `v0.2.7`.
> **Proposed release target:** `v1.1.0` (provisional; not locked).
> **Versioning note:** The repository currently records `VERSION=1.0.1-dev`. This backlog does not change `VERSION`, `gotorch.Version`, `Makefile`, `BASE_REF`, tags, or release metadata. If `v1.1.0` is formally selected, perform that version-target transition under `docs/release/VERSIONING.md` as a separate reviewed change.

> **Priority:** P0
> **Dependencies:** TASK_32, TASK_33, TASK_34, TASK_35, TASK_36
> **Related:** [TASK.md](TASK.md) §3.2; [TASK_12.md](TASK_12.md); [TASK_25.md](TASK_25.md); [TASK_31.md](TASK_31.md); [COMPETITIVE_TARGETS.md](COMPETITIVE_TARGETS.md); [PERFORMANCE_BASELINES.md](../../public/guides/PERFORMANCE_BASELINES.md); [TESTING_BENCHMARKS.md](../../public/guides/TESTING_BENCHMARKS.md); [VERSIONING.md](../../release/VERSIONING.md)

## 1. Problem statement

TASK_12 already owns GoTorch's benchmark collection, regression comparison, external-framework harness, and reporting policy. TASK_37 must reuse that infrastructure rather than create a competing benchmark system. Its purpose is to establish whether the new model-loading, decoder, training, LoRA, and quantized-execution paths work together and to produce fair, reproducible evidence against selected frameworks.

A release label is not a competitive result. Passing an isolated unit test is not an end-to-end workflow. The four explicit competitors are Candle, Burn, PyTorch, and TensorFlow, but they are not interchangeable products: comparison must use workload-specific strata described in [COMPETITIVE_TARGETS.md](COMPETITIVE_TARGETS.md), not a single blended score. Disclose hardware, model, inputs, precision/quantization, conversion overhead, and measurement methodology.

## 2. Goals

- Integrate the declared TASK_32–TASK_36 capability subset into repeatable workflows.
- Reuse TASK_12 benchmark tooling and policies.
- Compare only workloads that can be made technically comparable across GoTorch, PyTorch, Candle, and Burn; include TensorFlow only where an equivalent workload and model path exist.
- Publish correctness, performance, memory, and platform evidence with limitations.
- Prepare a release-readiness decision without changing version identity or publishing a tag as part of this task plan.

## 3. Checklist

### T37.0 — Integration scope and benchmark audit

- [ ] Audit TASK_12 harnesses, benchmark schemas, platform baselines, regression gates, and prior framework comparisons.
- [ ] Map each planned capability to source, integration test, fixture, documentation, and benchmark evidence.
- [ ] Select one primary model architecture and pinned checkpoint shared across the compared implementations where feasible.
- [ ] Define which workloads are comparable, partially comparable, or not comparable; exclude invalid comparisons.
- [ ] Define cold-cache and warm-cache procedures, repetitions, statistics, and noise controls before collecting results.

### T37.1 — End-to-end workflow qualification

- [ ] Load the pinned checkpoint using TASK_32 and validate model/tokenizer identity.
- [ ] Run deterministic tokenization, prefill, incremental generation, cancellation, and repeated-request lifecycle.
- [ ] Run decoder inference through eager and compiled paths where TASK_33 declares support.
- [ ] Run a bounded SFT workflow using TASK_34 and verify checkpoint resume.
- [ ] Run LoRA training, adapter save/load, and inference using TASK_35 where supported.
- [ ] Verify quantized execution and explicit fallback behavior using TASK_36.
- [ ] Test malformed inputs, memory limits, cancellation, repeated load/close, and concurrent requests.
- [ ] Verify the mandatory Pure Go CPU baseline builds and runs without Python, Rust, C, or C++ toolchains/runtime. Optional isolated adapters must be disabled or reported separately and must not be counted as the Pure Go baseline.

### T37.2 — Competitive benchmark protocol

- [ ] Reuse TASK_12 collectors and result schema; do not introduce a second benchmark format.
- [ ] Use identical hardware, OS, power policy, thread budget, model revision, tokenizer, prompts, and sequence lengths where possible.
- [ ] Record framework version, compiler/toolchain, backend, build flags, BLAS settings, thread count, precision, and quantization.
- [ ] Compare CPU inference metrics: load time, prefill latency, time-to-first-token, decode tokens/second, inter-token latency, peak RSS, and output correctness.
- [ ] Compare training only for matching objectives, model sizes, batch/token budgets, optimizer settings, and precision; otherwise mark the results non-comparable.
- [ ] Treat Candle, Burn, PyTorch, and TensorFlow as explicit comparison targets. Build a common CPU tensor/operator suite that all four can run, then add NN training, decoder inference, SFT, and LoRA suites only where each framework can execute the same model semantics and data.
- [ ] Do not silently omit TensorFlow: record each framework/workload as comparable, partially comparable, unsupported, or not run, with a precise reason. Do not substitute a different model, precision, dataset, or objective and call it a head-to-head result.
- [ ] Keep model conversion/export time separate from native model load and steady-state execution; report both end-to-end user cost and isolated runtime cost.
- [ ] Separate pure kernel microbenchmarks from complete model execution.
- [ ] Report medians and dispersion over repeated runs; retain raw output and machine-readable result files.
- [ ] Publish per-workload results and a capability-gap matrix for Candle, Burn, PyTorch, and TensorFlow. Do not claim an overall framework ranking from a small, workload-specific comparison.

### T37.3 — Platform and compatibility qualification

- [ ] Run the declared GoTorch CPU path natively on Windows AMD64, Linux AMD64, and Linux ARM64 where the model fixture and memory limits permit; distinguish native runtime qualification, cross-build, and intentionally skipped large-fixture runs.
- [ ] Distinguish native test execution from cross-compilation; do not label cross-build as runtime qualification.
- [ ] Record backend availability and fallback path per platform.
- [ ] Re-run API compatibility checks against the chosen supported baseline.
- [ ] Update migration notes for any intentional public API change.
- [ ] Keep physical GPU, TPU, NPU, and separate-host distributed support outside the claims unless independently qualified.
- [ ] Do not close TASK_20/P24-008 merely because TASK_37 produced one benchmark report; close it only if the full TASK_20 cross-platform comparability criteria are satisfied and TASK_20/TASK_25 are updated with evidence.

### T37.4 — Release and documentation readiness

- [ ] Reconcile TASK_32–TASK_36 status with source, tests, benchmark evidence, and public docs.
- [ ] Update README, CHANGELOG Unreleased, architecture docs, model support matrix, known limitations, and performance reports.
- [ ] Confirm signed-tag, immutable-tag, checksum, SBOM, provenance, GitHub Release, Go Proxy, and consumer-installation gates from TASK_25 remain effective.
- [ ] Confirm the selected release version satisfies VERSIONING.md, including all retracted-version ordering rules.
- [ ] If `v1.1.0` is selected, perform a separate reviewed transition of `VERSION`, `gotorch.Version`, and Makefile mirrors to the appropriate development/release state before tagging.
- [ ] Obtain maintainer sign-off based on the complete evidence set; do not mark this task complete on documentation alone.

## 4. Non-goals

- Rebuilding TASK_12's benchmark system or duplicating its result schema.
- Producing a single universal score across dissimilar frameworks and hardware paths.
- Claiming PyTorch/TensorFlow feature parity or drop-in API compatibility.
- Claiming production multi-host execution from single-host benchmarks; TASK_31 remains independently open until its physical-host criteria are met.
- Closing TASK_20/P24-008 by implication from a narrow TASK_37 workload or a cross-build.
- Requiring physical GPU/TPU/NPU execution for a CPU-focused release, or claiming it without device evidence.
- Publishing a release tag or changing version files merely because this checklist is complete.

## 5. Exit criteria

- The declared model-loading, inference, training, adapter, and quantized-execution workflows pass their end-to-end tests.
- Benchmark data is reproducible, workload-comparable, machine-readable, and accompanied by complete environment metadata.
- Correctness and numerical boundaries are documented alongside performance results.
- Platform claims match native verification, not cross-build assumptions.
- Release readiness is approved only after TASK_25's immutable release and supply-chain gates are verified.

Completion of TASK_37 authorizes a release-readiness review, not automatic release publication.