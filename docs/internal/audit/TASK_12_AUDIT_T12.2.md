# TASK 12 Audit — T12.2 Compiler and Execution Benchmarks

> Date: 2026-12-07
> Scope: TASK_12 / T12.2 compiler and execution benchmarks: graph construction, inference, validation, pass pipeline, execution-plan creation, memory planning, compile-cache hit/miss, compile time, cold-start, steady-state execution; no-opt vs optimized graphs; fusion benefit/overhead by graph size; memory peak, allocations, dispatch counts, worker scaling; TASK_5 supported workload corpus.
> Status: T12.2 complete. Headline result is negative and must be quoted as such: on this host/backend, fused elementwise execution is slower in wall time than unfused despite fewer dispatches (section 4).

Classification: Kanonik TASK.md: TASK_12 workstream row / TASK_12.md: T12.2 / Off-task: none. Protocol follows [TASK_12_AUDIT_T12.0.md](TASK_12_AUDIT_T12.0.md) section 3 (fixture clones outside the timed region for mutating passes).

## 1. What was broken and fixed in existing benchmarks

The pre-existing pass benchmarks measured repeated passes on one shared graph. `ConstantFold`, `EliminateDeadCode`, `FuseGraph`, and the full pipeline mutate the graph, so after the first iteration they mostly measured no-ops on already-transformed graphs; `AssignInferredOutputs` was measured on an already-assigned graph; `BenchmarkFusionOverhead` timed its `Clone` together with fusion; `BenchmarkFusionBenefitSmall/Large` ran their work once per invocation with no `b.N` loop (ns/op was meaningless); `BenchmarkMemoryBranchAndReuse` timed only the `PeakBytes()`/`AllocatorID` getters and registered its metrics before `ResetTimer`, which clears them.

Fixes in `src/compiler/compile_bench_test.go`:

- `benchGraphRaw` (construction without inference commit) + `benchCloneGraph` helper; each mutating-pass iteration clones with the timer stopped (`StopTimer`/`StartTimer`), so timed iterations always start from the same state.
- `BenchmarkAssignInferredOutputs` now assigns fresh raw clones; `BenchmarkFullCompilePipeline` starts from a fresh raw clone per iteration.
- `BenchmarkFusionBenefitSmall/Large` now loop over fresh clones and report `nodes-fused` after the loop.
- `BenchmarkFusionOverhead` excludes clone cost from the timed region.
- `BenchmarkMemoryBranchAndReuse` now times `NewMemoryPlan` itself and reports `peak-bytes`/`max-allocators`/`total-bytes` after the loop (branch graph 128: plan creation ≈13.2 µs/op median in the verification run, 71 allocs/op, peak 262144 B, total 393216 B, max-allocators 4).
- `BenchmarkInferGraph` needed no fix: `InferGraph` is documented and implemented non-mutating (it clones internally, and that clone is legitimately part of its cost).
- Eager/Compiled/Optimized execution benchmarks are now explicitly commented as dispatch-overhead-only measurements (fake `benchExecutor`, nil inputs); they were never real-compute comparisons.

Recorded baselines for these benchmarks (including the T12.0 collector rows for `BenchmarkNewExecutionPlan`/`BenchmarkFullCompilePipeline`) describe the old mutated-graph semantics for the pass benchmarks and must not be compared against post-fix numbers as a regression/improvement. `NewExecutionPlan` itself does not mutate the graph (validates semantics, reads nodes), so its series remains comparable.

## 2. Coverage after this change

| Checklist area                           | Benchmark(s)                                                                                                                                                                                                           | Notes                                                                                                                                                                                                                                                             |
| ---------------------------------------- | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Graph construction                       | **New** `BenchmarkGraphConstruction` (adds=4/64/256, vec=64)                                                                                                                                                           | Pure `NewGraph`/`AddValue`/`AddNode`; medians 11,995 / 64,771 / 221,943 ns/op — roughly linear ≈0.9 µs/node on this host.                                                                                                                                         |
| Inference                                | `BenchmarkInferGraph`, `BenchmarkAssignInferredOutputs` (fixed)                                                                                                                                                        | Non-mutating vs committing paths measured separately.                                                                                                                                                                                                             |
| Validation                               | **New** `BenchmarkGraphValidation` (`validate`/`semantics` × nodes=4/64/256)                                                                                                                                           | At 64 nodes: Validate ≈28.0 µs, ValidateSemantics ≈54.3 µs median.                                                                                                                                                                                                |
| Pass pipeline                            | `BenchmarkConstantFold`, `BenchmarkEliminateDeadCode`, `BenchmarkFuseGraph`, `BenchmarkFullCompilePipeline` (all fixed), `BenchmarkFusionOverhead` (fixed)                                                             | Full pipeline on the 3-node bench graph: ≈98.1 µs median post-fix. Fusion pass alone on the 64×64 elementwise graph: ≈51.8 µs.                                                                                                                                    |
| Execution-plan creation                  | `BenchmarkNewExecutionPlan`, `BenchmarkCompileTime`                                                                                                                                                                    | Unchanged semantics (non-mutating); already in the T12.0 collector series.                                                                                                                                                                                        |
| Memory planning                          | `BenchmarkMemoryPlanCreation` (**new**, chain 64×256), `BenchmarkMemoryBranchAndReuse` (fixed)                                                                                                                         | Plan-creation medians plus peak/total/allocators metrics per graph shape.                                                                                                                                                                                         |
| Compile cache hit/miss                   | **New** `BenchmarkCompileCache` (`hit`/`miss` × nodes=16/64)                                                                                                                                                           | See section 3.                                                                                                                                                                                                                                                    |
| Compile time / cold-start / steady-state | `BenchmarkCompileTime`, `BenchmarkExecutionEngineColdStart`, `BenchmarkFirstRunVsSteadyState`, `BenchmarkSessionCompile`, `BenchmarkSessionRunSteadyState`                                                             | Cold-start benchmarks report first-run as a metric on the same engine used for steady-state.                                                                                                                                                                      |
| No-opt vs optimized                      | `BenchmarkEagerExecution`/`BenchmarkCompiledExecution`/`BenchmarkOptimizedExecution` (dispatch-only, fake executor), `BenchmarkFused*` vs `BenchmarkUnfused*` (real CPUExecutor), **new** `BenchmarkFusionChainLadder` | Real-compute comparisons are the Fused/Unfused pair and the ladder; the fake-executor series isolates dispatch cost only.                                                                                                                                         |
| Fusion benefit/overhead by graph size    | **New** `BenchmarkFusionChainLadder` (adds=2/8/32/128, vec=16384, fused vs unfused, verified outputs) + fixed `BenchmarkFusionBenefitSmall/Large`/`BenchmarkFusionOverhead`                                            | Section 4.                                                                                                                                                                                                                                                        |
| Memory peak / allocations / dispatch     | `peak-heap-bytes` sampling in all cases; `steps` metric (ladder/Fused series), `dispatches` metric (Session corpus steady-state)                                                                                       | `peak-heap-bytes` remains process-global sampled heap (T12.0 caveat), not RSS.                                                                                                                                                                                    |
| Worker scaling                           | **New** `BenchmarkExecutionWorkerScaling` (8 independent chains, vec=4096; sequential 1 worker vs `RunParallel` 2/4/8)                                                                                                 | Section 5.                                                                                                                                                                                                                                                        |
| TASK_5 workload corpus                   | **New** `BenchmarkSessionCorpusCompile` + `BenchmarkSessionCorpusRunSteadyState` over all 7 `t510Corpus` cases (elementwise-chain, mlp-matmul, broadcast-add, transpose, sum-axes, softmax, constant-mul)              | Steady-state verifies Session output vs `RunEager` clone before timing (T5.10 pattern); compile uses fresh graphs per iteration. Session compile medians observed 30.9–62.3 µs across cases; steady-state 13.7–27.1 µs (tiny fixtures — regression signals only). |

## 3. Compile cache: hit is cheaper, not free

Medians (count 3, 100 ms): nodes=16 miss 362,554 ns/op vs hit 200,308 ns/op; nodes=64 miss 1,334,531 vs hit 625,996 ns/op. The hit path still pays semantic-key construction (`GetForGraph` fingerprinting) plus a full `AssignInferredOutputs` on the target graph (the documented postcondition that the caller's graph is fully inferred), so hits measure ≈45–47% of miss cost here, not ≈0. Cache accounting is reported per run (`cache-hits`/`cache-misses` metrics from `Stats()` deltas) so a mislabeled hit/miss series would be visible in raw output.

## 4. Fusion: dispatch win, wall-clock loss (elementwise), small win (matmul+relu)

Verified-output steady-state medians, vec=16384 f32 chains (ladder; outputs compared against independently computed sums+relu before timing in both paths):

| adds | fused ns/op | unfused ns/op | fused steps | unfused steps |
| ---: | ----------: | ------------: | ----------: | ------------: |
|    2 |   2,970,378 |     1,173,612 |           3 |             4 |
|    8 |  11,091,330 |     3,474,355 |           — |             — |
|   32 |  43,071,133 |    11,290,544 |           — |             — |
|  128 | 171,999,600 |    44,244,033 |          66 |           130 |

The pre-existing single-pattern pair shows the same shape: FusedAddRelu 2,091,355 vs UnfusedAddRelu 577,926 ns/op median (steps 2 vs 3), while FusedMatMulRelu (≈365 µs median, noisy) vs UnfusedMatMulRelu (≈442 µs) is the one comparison where fusion is not slower. Fused runs move fewer bytes and allocate less (e.g. ladder nodes=2: 532,169 B/op / 166 allocs fused vs 1,779,880 B/op / 227 allocs unfused), consistent with removing intermediate tensors — but the reference fused elementwise kernels cost more per element than the separate elementwise kernels on this host, overwhelming the traffic saving.

Break-even accounting: with per-run fused time higher at every measured size, there is no iteration count at which the ≈51.8 µs fusion-pass overhead (plus pipeline/lowering) is recovered for elementwise chains; the honest T12.2 statement is that fusion currently trades wall time for fewer dispatches/allocations on the reference backend. Any future claim of fusion benefit must be re-measured per pattern (as the matmul+relu pair shows, the answer is pattern-dependent) and must include compile overhead. Making the fused elementwise kernel faster is compiler/kernel work beyond T12.2; this change records the evidence and the before-numbers.

## 5. Worker scaling (parallel execution)

8 independent add+relu chains, vec=4096, real CPUExecutor, outputs verified per configuration before timing. Medians: sequential/1 worker 1,351,093 ns/op; parallel/2 1,188,640; parallel/4 1,004,124; parallel/8 1,035,912 ns/op. Scaling saturates around 4 workers (≈1.35× over sequential) for this small-step graph — wave scheduling and per-step dispatch dominate at vec=4096. This is a scaling-efficiency signal for this graph shape only; the compute-package worker-scaling series (T12.1) remains the kernel-level scaling record.

## 6. Commands run and raw evidence

Host: Windows AMD64, AMD Ryzen 5 5600G (12 logical), Go 1.27.4 windows/amd64, local default environment. Raw outputs retained locally for this session: `t12_2_fixed.txt`, `t12_2_new.txt` under the session temp directory.

```powershell
go test ./src/compiler -run '^$' -bench 'Benchmark(InferGraph|AssignInferredOutputs|ConstantFold|EliminateDeadCode|FuseGraph|FullCompilePipeline|FusionOverhead|FusionBenefitSmall|FusionBenefitLarge|MemoryBranchAndReuse)$' -benchtime=100ms -count=3 -benchmem
go test ./src/compiler -run '^$' -bench 'Benchmark(GraphConstruction|GraphValidation|MemoryPlanCreation|CompileCache|FusionChainLadder|ExecutionWorkerScaling|SessionCorpusCompile|SessionCorpusRunSteadyState)$' -benchtime=100ms -count=3 -benchmem
go test ./src/compiler -run '^$' -bench 'Benchmark(Fused|Unfused)(AddRelu|MatMulRelu)Execution$' -benchtime=100ms -count=3 -benchmem
go test ./src/compiler -count=1
go vet ./src/compiler
```

Collector note: the T12.0 scheduled collector selection includes `BenchmarkNewExecutionPlan`, `BenchmarkFullCompilePipeline`, and `BenchmarkExecutionEngineColdStart` by substring/name filter. Post-fix `FullCompilePipeline` numbers will differ from the recorded series because the measured semantics changed (fresh graph per iteration); the collector summary will show the jump without explanation unless the series is annotated. Folding the new T12.2 series into the collector belongs to T12.7 reporting, where the re-baselining must be declared.

## 7. T12.2 checklist status

- [x] Measure graph construction, inference, validation, pass pipeline, execution-plan creation, memory planning, cache hit/miss, compile time, cold-start, and steady-state execution. (Section 2; construction/validation/memory-planning/cache added, pipeline/plan/cold/steady measured with corrected fixtures.)
- [x] Compare no-opt/reference and optimized graphs. (Fused vs unfused real execution; eager/compiled/optimized dispatch series explicitly labeled dispatch-only.)
- [x] Measure fusion benefit and overhead for different graph sizes. (Chain ladder 2–128 adds + fixed benefit/overhead benchmarks; benefit reported as negative for wall time with dispatch/allocation accounting in section 4.)
- [x] Record memory peak, allocation count, kernel dispatch, and worker scaling. (`peak-heap-bytes`, allocs/op everywhere, `steps`/`dispatches` metrics, `BenchmarkExecutionWorkerScaling`.)
- [x] Include TASK_5 supported workload corpus. (`BenchmarkSessionCorpusCompile`/`BenchmarkSessionCorpusRunSteadyState` over all 7 t510 cases with eager-clone correctness checks.)

Acceptance met: optimization benefit is reported only after compile overhead and correctness are accounted — and for elementwise fusion on the reference backend the accounted result is a wall-clock regression, recorded as such rather than converted into a benefit claim.
