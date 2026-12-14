# TASK 44 — Optimized CPU Backend Competitive Qualification & Runtime Efficiency

> **Status:** Complete — T44.0–T44.6 evidence complete 2026-12-14 ([audit](../audit/TASK_44_AUDIT_T44.0.md) · [T44.1 record](../audit/TASK_44_PERFORMANCE_T44.1.md) · [T44.2 record](../audit/TASK_44_OPTIMIZATION_T44.2.md) · [T44.3 record](../audit/TASK_44_PERFORMANCE_T44.3.md) · [T44.4 record](../audit/TASK_44_VERIFICATION_T44.4.md) · [T44.6 decision](../audit/TASK_44_DECISION_T44.6.md)); clean-tree session at `4372b78` with native CI green; PyTorch-parity follow-up proposed as TASK_48 (not started). No capability is promoted by this document and no version/release change was made.
> **Priority:** P0 — competitive-performance evidence gap.
> **Target branch:** main.
> **Baseline inspected:** main at 221d31bfbcd2a2b1a818e5c4b8a6abea60b98a81 (2026-12-14); `src/`/`cmd/` identical to f49796e (`git diff f49796e..HEAD -- src cmd` empty).
> **Current supported module baseline:** v0.2.7; VERSION=1.0.1-dev is development metadata, not a supported published release.
> **Canonical scope:** TASK.md §3.2 and this document. No P0–P28 phase checkbox or release gate is changed by this planning document.
> **Dependencies:** TASK_12, TASK_28, TASK_37, TASK_43; reuse TASK_4, TASK_15, TASK_30, TASK_32, TASK_33 and TASK_36 where relevant.
> **Related:** TASK_12.md, TASK_28.md, TASK_30.md, TASK_37.md, TASK_43.md, RELEASE_CHECKPOINTS.md, PERFORMANCE_PRIORITY_CROSSWALK.md, and the public performance/CPU/model-interoperability guides.

---

## Priority coverage and task ownership

The six performance priorities previously discussed are not six new tasks. Their ownership is already split across existing workstreams. This table is a navigation aid; it does not change any task status or close any acceptance gate.

| Priority | Canonical owner | Exact scope / boundary |
| --- | --- | --- |
| P0 CPU Performance Engineering | TASK_28 (completed profiling/optimization baseline) + TASK_44 T44.1–T44.2 | Qualify Pure Go, SIMD and OpenBLAS on comparable workloads; profile end-to-end bottlenecks and optimize only measured hotspots. |
| P0 Fair Competitive Benchmarking | TASK_12 (benchmark system) + TASK_37/TASK_43 (existing comparative evidence) + TASK_44 T44.1/T44.4 | Reuse the existing collector, schemas, external harnesses and comparison rules. Close optimized-backend and clean-run evidence gaps; do not create a parallel benchmark system. |
| P0 Tensor Memory Optimization | TASK_4/TASK_15 and .agent/rules/02-tensor-memory.md (tensor/storage contracts) + TASK_30 (KV block/cache lifecycle) + TASK_44 T44.2 | Measure copy, staging, allocation, dispatch and memory costs. Reuse existing off-heap, mapped-storage and KV-block implementations; do not reimplement ownership or memory managers. |
| P1 LLM Runtime Optimization | TASK_30 (incremental inference/KV foundation), TASK_32 (checkpoint assembly), TASK_33 (decoder compiler), TASK_36 (GGUF Q6_K), and TASK_44 T44.3 | Verify the exact checkpoint path used by each benchmark, especially whether pinned SafeTensors uses incremental KV. Reuse existing runtime; do not build a second KV-cache engine. |
| P1 Hardware Acceleration | TASK_15–TASK_17 | Physical GPU/TPU/NPU discovery, transfer, kernel execution, parity and device-specific evidence remain in the existing hardware workstream. TASK_44 makes no hardware-acceleration claim. |
| P1 Distributed Qualification | TASK_31 | Independent physical-host qualification remains TASK_31. Same-host multi-process, loopback, WSL2 or simulated tests cannot close its physical multi-host gate. |

Do not create TASK_46–TASK_48 as separate canonical workstreams now. Their proposed scopes (tensor memory, incremental LLM/KV and fair/reproducible benchmarking) are already covered by TASK_44 T44.2–T44.4 and the earlier owning tasks. First execute T44.0: if its source audit proves a distinct, unowned gap that cannot fit the existing acceptance criteria, record the evidence and only then propose a new task with a non-overlapping boundary.

## 1. Problem statement

GoTorch has three CPU execution paths with different roles:

1. Pure Go scalar kernels — mandatory correctness and portability reference.
2. Experimental Go SIMD kernels — optional, architecture- and operation-limited acceleration.
3. Optional OpenBLAS integration — native-library acceleration for a bounded dense linear-algebra subset.

TASK_12 owns benchmark infrastructure and requires these backend paths to be measured separately. TASK_28 completed a round of CPU profiling and targeted kernel optimizations. TASK_37 and TASK_43 reused that infrastructure for comparisons with PyTorch, TensorFlow, Candle and Burn.

The remaining gap is narrower than building another benchmark system:

- The headline cross-framework W1 results in TASK_37/TASK_43 use the GoTorch Pure Go scalar path. They establish that this reference path did not win the measured workloads; they do not establish SIMD or OpenBLAS performance against the optimized paths of other frameworks.
- The SIMD differential/benchmark CI job and OpenBLAS benchmark CI job are separate GoTorch measurements. They are not same-host competitive comparisons against Candle, Burn, PyTorch and TensorFlow.
- The pinned SmolLM2 timing test in src/interop/hf_checkpoint_bench_t37_test.go calls forwardDecoderOnly for each generation step. That is a full-forward measurement, not evidence for incremental KV-cache decode. A decode comparison must use an actually implemented and correctness-qualified incremental path on both sides, or mark the comparison unsupported.
- Some historical memory numbers use different metrics (for example, Go heap allocation versus another process's RSS). Those values must remain separately labeled and must not be presented as directly comparable.

TASK_44 closes these evidence gaps and introduces code-level optimization only when a controlled profile identifies a material bottleneck not already addressed by TASK_28. It does not replace TASK_12, TASK_28, TASK_37 or TASK_43.

## 2. Objective

Produce a reproducible, same-workload qualification of GoTorch's best supported CPU execution path for each operation, and a fair model-inference comparison only for model paths that can be run equivalently.

The result must answer:

- Which workloads should use Pure Go, SIMD or OpenBLAS?
- What is the end-to-end benefit after dispatch, staging, copies, allocations and thread coordination?
- Which exact workloads are competitive, partially competitive, behind or unsupported on the measured host?
- Does the real incremental LLM path behave differently from historical full-forward timing?
- Which bottlenecks require implementation, and which are limitations of the supported subset?

A win on one kernel is not a framework-wide win. No aggregate leaderboard is required or permitted without a separately justified weighting method.

## 3. Engineering principles and guardrails

1. Reuse TASK_12 collectors, schemas, comparison policy and raw-result conventions. Do not build a second general-purpose benchmark system.
2. Correctness/parity is a prerequisite for every comparable result. Optimized kernels must match the Pure Go reference within documented tolerances.
3. Record the backend actually selected by runtime dispatch, including fallback reason. A build tag, config flag, registry entry or capability bit is not proof that the measured invocation used that backend.
4. Compare OpenBLAS only on operations it implements and SIMD only on its supported dtype/layout/operation subset.
5. Compare on the same host with matched hardware, OS, workload, input, dtype, layout, thread budget and warm-up policy. Keep 1-thread and fixed multi-thread strata separate.
6. Report Pure Go, SIMD, OpenBLAS, eager, compiled, cold-start and steady-state results separately. Do not silently amortize compile or conversion time.
7. Measure end-to-end cost including dispatch, layout conversion, staging, allocation, synchronization and library-call overhead. Kernel-only timing is diagnostic, not the sole result.
8. Do not promise GoTorch must beat every competitor. Require honest evidence, explained trade-offs and measurable improvements on identified bottlenecks.
9. Python, Rust, BLAS and vendor libraries remain isolated/optional. The supported Pure Go core must not acquire hidden dependencies.
10. Do not change VERSION, gotorch.Version, go.mod, Makefile, tags, release artifacts or GitHub Releases under this task.

## 4. Work breakdown

### T44.0 — Baseline and evidence audit

- [x] Re-read TASK_12, TASK_28, TASK_37 and TASK_43. Map each benchmark, artifact, profile and open caveat to this task. ([audit](../audit/TASK_44_AUDIT_T44.0.md) §3)
- [x] Record the exact main commit, clean/dirty state, toolchain, machine, OS, architecture, CPU features, RAM, power policy, thread settings and optional library versions. ([audit](../audit/TASK_44_AUDIT_T44.0.md) §2; `tools/gotorch-benchmark/inputs-t44/environment.txt`)
- [x] Verify compute backend selection and identify how a benchmark proves the backend actually used. ([audit](../audit/TASK_44_AUDIT_T44.0.md) §4; `inputs-t44/dispatch-*.json`)
- [x] Inspect existing Pure Go, SIMD and OpenBLAS coverage, including full dispatch and storage-staging costs. ([audit](../audit/TASK_44_AUDIT_T44.0.md) §5)
- [x] Reproduce at least one retained TASK_43 W1 result using historical pinned harness versions before changing versions or workloads. ([audit](../audit/TASK_44_AUDIT_T44.0.md) §6; `inputs-t44/go-w1-*`, `pytorch-w1-*`)
- [x] Inspect real checkpoint generation paths and identify which pinned models expose a correctness-qualified incremental KV path. The existence of KVState/cache types does not prove a given checkpoint uses them. ([audit](../audit/TASK_44_AUDIT_T44.0.md) §7)
- [x] Record non-comparable and not-run workload pairs before implementation. ([audit](../audit/TASK_44_AUDIT_T44.0.md) §8)

**Acceptance:** an audit record maps each proposed comparison to existing source, test, harness, fixture, backend and exact evidence gap. No duplicate harness or package is proposed without a documented reason.

### T44.1 — Same-host optimized CPU backend comparison

- [x] Reuse the TASK_12 collector and existing isolated harnesses to compare Pure Go, Go SIMD on supported CPU-feature/operation subsets, and OpenBLAS on supported CBLAS operations. ([record](../audit/TASK_44_PERFORMANCE_T44.1.md) §1, §3–§4; `tools/gotorch-benchmark/inputs-t441/{purego,simd,openblas}/`)
- [x] Compare against pinned PyTorch, TensorFlow, Candle and Burn harnesses. Refresh framework versions only in a separately labeled series. (Same pins as TASK_43; no refresh. [record](../audit/TASK_44_PERFORMANCE_T44.1.md) §1.1, §3, §5, §7)
- [x] Use identical input values, seed, dtype, shape, layout, operation semantics and output verification. ([record](../audit/TASK_44_PERFORMANCE_T44.1.md) §1.2)
- [x] Keep 1-thread and fixed multi-thread strata separate. Record requested and effective thread counts, including Go-worker/BLAS coordination. (1T primary; 4T matched; 12T bridge. [record](../audit/TASK_44_PERFORMANCE_T44.1.md) §5)
- [x] Include small-operation overhead, cache-sensitive sizes and larger throughput workloads. Reuse TASK_12/TASK_37 workload definitions where possible. ([record](../audit/TASK_44_PERFORMANCE_T44.1.md) §3–§6)
- [x] Record selected backend, fallback state, build flags, CPU feature snapshot, library identity/version and thread configuration. ([record](../audit/TASK_44_PERFORMANCE_T44.1.md) §2; `inputs-t441/dispatch-*.json`, per-series collector environments, OpenBLAS provenance §1.4)
- [x] Keep kernel-only timing separate from end-to-end operation timing. ([record](../audit/TASK_44_PERFORMANCE_T44.1.md) §6; `inputs-t441/kernelonly-simd.txt`)
- [x] Classify each framework/workload as comparable, partially comparable, unsupported or not run. Preserve failures and never substitute a different workload to fill a gap. ([record](../audit/TASK_44_PERFORMANCE_T44.1.md) §9)

**Acceptance:** comparable same-host workloads are reproducible; GoTorch backends remain separate; unsupported combinations and raw evidence are retained.

### T44.2 — Targeted storage, staging and dispatch efficiency

- [x] Use CPU/allocation profiles from T44.1 to rank end-to-end bottlenecks by contribution to real workload time. ([record](../audit/TASK_44_OPTIMIZATION_T44.2.md) §2; `tools/gotorch-benchmark/inputs-t442/profiles-before/`)
- [x] Identify whether each bottleneck is compute, memory bandwidth, repeated conversion/copy, allocation/GC, dispatch, scheduling, synchronization or external-library overhead. ([record](../audit/TASK_44_OPTIMIZATION_T44.2.md) §3)
- [x] Re-check TASK_28 fixes before proposing code changes. Do not reimplement completed elementwise/reduction/convolution staging or MatMul-order work without evidence of regression or a newly exposed limitation. ([record](../audit/TASK_44_OPTIMIZATION_T44.2.md) §4)
- [x] Select only high-impact justified changes. Typed staging buffers, dispatch amortization, thresholds, layout handling, fusion and BLAS thread coordination are investigation candidates, not pre-approved implementations. (Three changes selected and implemented; see [record](../audit/TASK_44_OPTIMIZATION_T44.2.md) §1, §5)
- [x] Preserve tensor ownership/borrow/retain/drop semantics. Buffer reuse cannot outlive a consumer, async operation, graph run or backend call. ([record](../audit/TASK_44_OPTIMIZATION_T44.2.md) §5)
- [x] Preserve safe CPU-feature detection, operation/dtype/layout gates and Pure Go fallback. ([record](../audit/TASK_44_OPTIMIZATION_T44.2.md) §5–§6)
- [x] Differential-test every optimized change against Pure Go, including boundary sizes, tails, layout rejection/fallback and repeated/concurrent use where relevant. ([record](../audit/TASK_44_OPTIMIZATION_T44.2.md) §6)
- [x] Retain before/after artifacts from the same clean host and configuration. ([record](../audit/TASK_44_OPTIMIZATION_T44.2.md) §7; `tools/gotorch-benchmark/inputs-t442/{before,after,after-collector}/`)

**Acceptance:** each code change links a measured bottleneck, correctness tests, material before/after evidence and documented trade-off. If profiles do not justify code changes, close with evidence and do not add speculative optimization code.

### T44.3 — Real model inference path qualification

- [x] Reuse checksum-pinned model/tokenizer artifacts already qualified by TASK_30/TASK_32/TASK_37. Prefer pinned SmolLM2 SafeTensors and an already-qualified GGUF path as separate lanes. ([record](../audit/TASK_44_PERFORMANCE_T44.3.md) §1, §5; GGUF lane attempted and evidenced unsupported)
- [x] Audit the actual model object and generator path to determine whether incremental KV execution is implemented for that exact checkpoint and backend. ([record](../audit/TASK_44_PERFORMANCE_T44.3.md) §1)
- [x] Where incremental KV is supported, measure prefill and incremental decode separately and verify token/output parity before timing. Report full-forward fallback separately. ([record](../audit/TASK_44_PERFORMANCE_T44.3.md) §2–§3; Go incremental logits bit-identical to full-forward)
- [x] If the exact checkpoint has no verified incremental implementation on either side, mark the comparison unsupported/not run; never relabel full-forward timing as incremental generation. ([record](../audit/TASK_44_PERFORMANCE_T44.3.md) §5–§6)
- [x] Measure download separately from local file loading. Separate inspection, shard reads, conversion/dequantization, tensor binding, warm-up, first prefill, first token and steady-state decode. ([record](../audit/TASK_44_PERFORMANCE_T44.3.md) §2; snapshots were pre-existing and digest-verified, no download inside timing)
- [x] Record prompt/generated token counts, batch, concurrency, context length, dtype, quantization, tokenizer revision, model digest and cache settings. ([record](../audit/TASK_44_PERFORMANCE_T44.3.md) §1–§3; `tools/gotorch-benchmark/inputs-t443/environment.txt`)
- [x] Report TTFT, prefill latency, decode inter-token latency, tokens/second, latency percentiles, output correctness and resource use. Keep cold and warm runs separate. ([record](../audit/TASK_44_PERFORMANCE_T44.3.md) §2–§4, §7 limitations on sample sizes)
- [x] Measure process RSS consistently for all compared processes where possible. Record Go heap as an additional Go-specific metric; never compare Go heap directly with another framework's RSS. ([record](../audit/TASK_44_PERFORMANCE_T44.3.md) §4)
- [x] Compare PyTorch, Candle, Burn and TensorFlow only when architecture, weights, tokenizer, precision, generation semantics and execution path can be reproduced. ([record](../audit/TASK_44_PERFORMANCE_T44.3.md) §6 matrix)

**Acceptance:** at least one real-model path has clean, pinned and repeatable GoTorch measurements with correct output and separated load/prefill/decode phases. External comparisons are published only for matching paths and equivalent output semantics.

### T44.4 — Reproducibility, regression and platform verification

- [x] Run comparisons from a clean tree and retain raw artifacts, scripts, pinned harnesses/lockfiles, commands and environment metadata. ([record](../audit/TASK_44_VERIFICATION_T44.4.md) §2; clean worktree at `4372b78`, collector `git_dirty=false`; `tools/gotorch-benchmark/inputs-t444/`)
- [x] Repeat the comparison in a second collection session or independent run. Do not select only the fastest sample. ([record](../audit/TASK_44_VERIFICATION_T44.4.md) §2, §4)
- [x] Reuse TASK_12 statistics and regression policy: median, dispersion, 10% materiality/CV rules, and the existing allocation gate. Do not weaken them. ([record](../audit/TASK_44_VERIFICATION_T44.4.md) §6)
- [x] Keep noisy/inconclusive results visible as warnings, not as successful performance claims. ([record](../audit/TASK_44_VERIFICATION_T44.4.md) §3)
- [x] Run correctness and relevant native CI on Windows AMD64, Linux AMD64 and Linux ARM64. Benchmark only where both compared frameworks and the selected backend are available. (Go CI run 49202733232 and Documentation run 49202733200, both success on `4372b78`; [record](../audit/TASK_44_VERIFICATION_T44.4.md) §1, §5)
- [x] Verify default Pure Go builds without Python, Rust, CGo, OpenBLAS or accelerator SDKs. ([record](../audit/TASK_44_VERIFICATION_T44.4.md) §5)
- [x] Verify optional SIMD/OpenBLAS builds and runtime fallback independently. ([record](../audit/TASK_44_VERIFICATION_T44.4.md) §1, §5; `inputs-t444/dispatch-*.json`)
- [x] Do not put unstable wall-clock thresholds in ordinary unit tests; use retained artifacts and the existing regression system. ([record](../audit/TASK_44_VERIFICATION_T44.4.md) §6)

**Acceptance:** correctness and portability pass on the supported native CI matrix; competitive results are reproducible for every declared comparison host; unavailable platform/backend pairs are documented.

### T44.5 — Evidence report and documentation convergence

- [ ] Produce docs/internal/audit/TASK_44_AUDIT_T44.0.md with source-level audit, scope decisions and unresolved limitations.
- [x] Produce docs/internal/audit/TASK_44_PERFORMANCE_T44.1.md with raw artifact index, methodology, backend selection, matched workload matrix, statistics, profiles, before/after changes and caveats. (Before/after optimization evidence is in the T44.2 record, §7.)
- [x] Update PERFORMANCE_BASELINES.md only with clean, reproducible results. Keep historical TASK_37/TASK_43 data immutable and label new measurement series separately. (Additive TASK_44 clean-series section at commit `4372b78`; historical sections unchanged.)
- [x] Update CPU_COMPUTE.md, KNOWN_LIMITATIONS.md and inference documentation only when measured behavior/support boundaries change. (Registry-selection/staging clarifications in CPU_COMPUTE.md; SmolLM2 KV qualification + GGUF tied limitation in KNOWN_LIMITATIONS.md and MODEL_INTEROP.md.)
- [x] Update README.md and README.id.md only if current performance statements become inaccurate. Do not add a broad speed/superiority badge. (README.md SIMD statement aligned to registry-selected subset; README.id.md already stated the selected subset. No superiority claim added.)
- [x] Keep TASK.md, ROADMAP.md, RELEASE_CHECKPOINTS.md, AGENTS.md and the supplementary priority crosswalk synchronized. Do not alter P0–P28 completion counts or close unrelated gates. (Status synchronized in all five; no counts or unrelated gates touched.)
- [x] Ensure every changed source, benchmark script, fixture, package and dependency is listed in evidence with its reason. ([verification record](../audit/TASK_44_VERIFICATION_T44.4.md) §9 consolidated table; no new dependencies or fixtures, no new packages.)

**Acceptance:** documentation distinguishes measurements, derived metrics, partial comparisons, unsupported paths and open work. All task links validate.

### T44.6 — Final competitive-readiness decision

- [x] Review Pure Go, SIMD/OpenBLAS and external-framework results in separate workload-specific tables. ([decision record](../audit/TASK_44_DECISION_T44.6.md) §1–§3)
- [x] State which exact workloads are competitive, behind and by how much on the measured host, and which cannot be compared. ([decision record](../audit/TASK_44_DECISION_T44.6.md) §1–§3, §5)
- [x] Attribute improvements to kernel, staging/copy, dispatch, thread coordination or backend changes. ([decision record](../audit/TASK_44_DECISION_T44.6.md) §4)
- [x] Keep physical GPU/TPU/NPU and separate-host distributed qualification outside this task. ([decision record](../audit/TASK_44_DECISION_T44.6.md) §5)
- [x] Make no blanket compatibility or superiority claim about PyTorch, TensorFlow, Candle or Burn. ([decision record](../audit/TASK_44_DECISION_T44.6.md) §2, §6)
- [x] Complete native CI, docs validation, tests, vet, formatting, relevant race tests and benchmark-artifact checks. ([decision record](../audit/TASK_44_DECISION_T44.6.md) §5; Go CI 49202733232 + Documentation 49202733200 success on `4372b78`)

**Acceptance:** maintainer decision records pass, partial or blocked per workload/platform. No global framework ranking. Completion does not imply a new release or version change.

## 5. Repository, package and code scope

### 5.1 Reuse existing packages and tooling

No new reusable Go package is authorized by this task.

| Existing path | Permitted scope |
| --- | --- |
| src/compute/ | Backend-selection diagnostics, SIMD/OpenBLAS coverage, dispatch and kernel fixes justified by T44.1/T44.2. |
| src/tensor/, src/storage/ | Staging, ownership/lifetime and allocation fixes only when profiles identify a bottleneck. |
| src/compiler/, src/nncompile/ | Existing execution/fusion measurement or narrowly scoped fixes for a proven supported workload. |
| src/inference/, src/transformer/, src/generation/ | Model execution/KV instrumentation or correctness fixes for already declared support; no blanket architecture expansion. |
| src/interop/ | Pinned model timing/conformance using existing loaders and fixtures. |
| tools/gotorch-benchmark/ and existing isolated framework harnesses | Reuse/extend existing collectors and raw artifacts. No external runtime dependency enters the Go module. |
| docs/internal/audit/ and existing public guides | Audit/evidence records and support documentation. |

### 5.2 Candidate new files — conditional, not mandatory

Create a new file only if the existing file cannot be extended cleanly and T44.0 explains why:

- src/compute/competitive_backend_t44_test.go
- src/interop/hf_incremental_bench_t44_test.go, only if that checkpoint's incremental path exists and passes correctness
- docs/internal/audit/TASK_44_AUDIT_T44.0.md
- docs/internal/audit/TASK_44_PERFORMANCE_T44.1.md

Do not create candidate files merely to match their names. Prefer extending equivalent existing tests/harnesses where coherent.

### 5.3 Prohibited without a separate task/ADR

- A new top-level src/ package or duplicate tensor/compute/memory/benchmark subsystem.
- A new mandatory Go dependency or Python/Rust/C/C++ runtime dependency.
- A competing general-purpose benchmark schema/collector.
- A new GPU/TPU/NPU backend or physical-accelerator claim.
- A new model architecture, tokenizer family or checkpoint format added only to fill a benchmark table.
- Automatic backend selection that hides fallback, mutates process-wide thread settings or breaks Pure Go reference behavior.

If implementation requires a new reusable package, cross-package public contract, dependency or major architecture change, stop. Prepare a separately numbered follow-up task using the next unassigned ID confirmed against TASK.md and RELEASE_CHECKPOINTS.md; include the problem, package/API boundary, files, ownership/lifetime, dependencies, tests and migration plan. Obtain maintainer approval first.

## 6. Non-goals

- Re-run every historical benchmark without a specific evidence gap.
- Rebuild TASK_37/TASK_43 benchmark harnesses, schemas or compatibility matrices.
- Prove GoTorch beats every framework or publish one aggregate winner.
- Treat Pure Go reference timing as SIMD/OpenBLAS performance.
- Treat microbenchmark wins as end-to-end wins.
- Claim full Hugging Face/GGUF/ONNX/GPTQ/AWQ/EXL2 support from a benchmark fixture.
- Claim incremental KV execution where only full-forward execution was measured.
- Claim physical GPU/TPU/NPU or production multi-host capability.
- Change module versions, release tags or GitHub release metadata.

## 7. Definition of Done

TASK_44 is complete only when every applicable item below has evidence:

- [x] T44.0 distinguishes completed TASK_12/TASK_28 work from the specific TASK_44 gaps.
- [x] Same-host CPU comparisons include Pure Go, SIMD and OpenBLAS wherever each is supported, with equivalent operation semantics.
- [x] Actual backend selection and fallback are verified for every GoTorch result.
- [x] Optimizations, if any, are profile-driven, differentially correct and measured before/after on a clean host.
- [x] At least one real-model load/prefill/decode result is retained with exact model/tokenizer pins and correctness evidence.
- [x] Incremental KV is claimed only when the exact model path is proven to use it.
- [x] Memory metrics use comparable process-level measures or are explicitly identified as incomparable.
- [x] Raw artifacts, commit, scripts, versions, commands, environment, medians and dispersion are retained.
- [x] Relevant Windows AMD64, Linux AMD64 and Linux ARM64 correctness/native CI passes; optional backend availability is stated per platform.
- [x] Default core remains Pure Go and has no mandatory external runtimes/native libraries.
- [x] Public documentation and canonical task indexes match measured behavior.
- [x] Docs validation, formatting, tests, vet, relevant race tests and benchmark checks pass.
- [x] Maintainer review records pass, partial or blocked per workload family. No unsupported compatibility/superiority claim is made.

## 8. Expected deliverables

1. docs/internal/audit/TASK_44_AUDIT_T44.0.md — source and evidence audit.
2. docs/internal/audit/TASK_44_PERFORMANCE_T44.1.md — reproducible benchmark and optimization report.
3. Raw benchmark/profile artifacts under existing TASK_12-owned paths and isolated external harness directories.
4. Narrow source/test changes in existing packages only where supported by audit evidence.
5. Updated public performance/support docs and task indexes.
6. Maintainer decision separating CPU microbenchmark, tensor/NN, real-model inference, memory and platform verdicts.

**Planning note:** this document defines work to be performed. T44.0–T44.6
are complete (see the linked records): the competitive verdict is behind
PyTorch eager on every comparable workload measured (closest: MLP 1.8×,
matmul-256 2.0×), with no global ranking claimed. Further optimization
toward PyTorch parity is proposed separately as TASK_48.
