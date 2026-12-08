# TASK 12 Audit — T12.3 Training Benchmarks

> Date: 2026-12-07
> Scope: TASK_12 / T12.3 training benchmarks: training step/epoch, time-to-target-metric, samples/tokens per second, memory, checkpoint overhead; identical weights/init/data split/batch/precision/optimizer/seeds; data-wait vs compute separation; single-process vs distributed with communication overhead; convergence/quality metrics.
> Status: T12.3 complete. Acceptance gate honored throughout: no speed number below is reported without its quality metric (final loss, epochs-to-target) from the same run.

Classification: Kanonik TASK.md: TASK_12 workstream row / TASK_12.md: T12.3 / Off-task: none. Builds on the T7.9 evidence in [TASK_7_BENCHMARKS_T7.9.md](../planning/TASK_7_BENCHMARKS_T7.9.md), re-measured fresh below (several numbers drifted since T7.9 as the code changed; fresh values supersede).

## 1. Coverage

| Checklist area | Benchmark(s) | Notes |
|---|---|---|
| Training step / epoch | `BenchmarkMLPRecipeTrain` (2 epochs/op), `BenchmarkTransformerRecipeTrainEndToEnd`/`ComputeOnly` (1 epoch/op), `BenchmarkCollectSFTSamplesDataOnly` | Step granularity (single batch update) is inside the epoch benchmarks; no isolated single-step benchmark exists. Throughput metrics: samples/s, tokens/s, MiB/s for checkpoints. |
| Time-to-target-metric | **New** `BenchmarkMLPTimeToTargetLoss`, `BenchmarkTransformerTimeToTargetLoss` | Fresh identical recipe per iteration (build outside timer); callback stops training at the crossing epoch; `epochs-to-target` and `final-loss` reported per run. |
| Memory | `-benchmem` on all training benchmarks + **new** sampled `peak-heap-bytes` in the time-to-target benchmarks | B/op and allocs/op are per-op Go heap allocation, not peak RSS. |
| Checkpoint overhead | `BenchmarkTrainingCheckpointSave` / `BenchmarkTrainingCheckpointLoadRestore` (100,100 params), `BenchmarkDistributedCheckpointSave/Load`, `BenchmarkRecoverFromDeadWorker` | Fractions computed in section 4. |
| Data wait vs compute | End-to-end vs compute-only vs data-only trio on the identical transformer fixture | Section 3. |
| Single vs distributed | `BenchmarkTCPTransportRoundTrip`, `BenchmarkTCPTransportAllReduceTwoWorkers`, distributed checkpoint benchmarks, opt-in `TestMeasureMultiProcessScaling` | Composition in section 5; no end-to-end distributed *training-recipe* benchmark exists yet (declared gap). |
| Convergence/quality | `final-loss` + `epochs-to-target` metrics (new); pilot loss trajectories (section 2) | Throughput alone is never reported for the new benchmarks. |

## 2. Identical-fixture declaration and determinism evidence

Both time-to-target benchmarks measure GoTorch against itself across future changes, so the fixture contract is the comparison contract:

| Axis | MLP fixture | Transformer fixture |
|---|---|---|
| Weights/init | `nn.NewLinear` from `rand.NewSource(7)` (seed in config) | Model built per recipe with config seed 7 |
| Data split | 8 fixed samples (`y=2x+1`), `RandomSampler(8, 7)`, batch 4 | 6 fixed sequences (3 in + 1 target), `RandomSampler(6, 7)`, batch 2 |
| Precision | float64 layers and data | float32 |
| Optimizer | adam, lr 0.01 | sgd, lr 0.005 (the existing benchmark fixture override) |
| Scheduler | exponential, gamma 0.9 | constant |

Determinism was verified two ways. (a) Pilot: two fresh recipes per fixture produced byte-identical per-epoch loss trajectories (MLP: 590.37226 → 353.78081 over 30 epochs; Transformer: 3.1294108 → 0.23098458 over 10 epochs; both trials identical to every printed digit). (b) In-benchmark gate: before timing, two fresh 3-epoch runs must produce exactly equal `FinalLoss`, and a target run must reach the target; otherwise the benchmark fails instead of timing non-identical fixtures (`benchVerifyTargetFixture`).

Target justification from the pilot trajectories (fixture-relative milestones, not absolute quality claims):

- MLP target loss ≤ 400: first crossed at epoch 14 (394.17), a ≈32% reduction from the initial ≈590.37. Disclosure: this fixture converges slowly (exp-decayed Adam at lr 0.01); even at epoch 30 loss is ≈354. The target is a reproducible convergence milestone for regression comparison, not a claim of a good regression fit.
- Transformer target loss ≤ 0.5: first crossed at epoch 7 (0.38523), ≈84% below the initial 3.12941.

Stopping mechanism: `benchTargetCallback.OnEpochEnd` returns a sentinel error at the crossing epoch, which stops the run through the documented callback-error path in both trainers (generic `Trainer` for MLP, `SFTTrainer` via the recipe epoch-hook wrapper for Transformer). Epochs-to-target and final loss are read from the callback's epoch argument — note the generic trainer returns before updating `TrainResult.FinalLoss` for the stopping epoch, so the callback record (not `FinalLoss`) is the crossing-epoch truth.

## 3. Results (fresh medians, count 3, 100–200 ms)

Time-to-target (new; wall time includes data collection inside `Train`):

| Benchmark | ns/op (median) | epochs-to-target | final-loss | samples/s | tokens/s | B/op | allocs/op |
|---|---:|---:|---:|---:|---:|---:|---:|
| `BenchmarkMLPTimeToTargetLoss/target-loss=400` | 3,729,341 | 14 | 394.2 | 30,032 | — | 2,113,476 | 49,305 |
| `BenchmarkTransformerTimeToTargetLoss/target-loss=0.5` | 78,103,550 | 7 | 0.3852 | 537.7 | 2,151 | 80,359,296 | 625,505 |

Data-wait vs compute separation (transformer fixture, 1 epoch/op): end-to-end 13,499,662 ns/op; compute-only 12,887,000 ns/op; data-only collection 17,318 ns/op. Direct data collection is ≈0.13% of the end-to-end epoch; the end-to-end vs compute-only difference (≈0.6 ms, ≈4.5%) is within this fixture's run-to-run variance and should not be read as a precise data-wait measurement — the data-only benchmark is the measurement, the trio is the method. `BenchmarkMLPRecipeTrain` (2 epochs/op, existing series): 1,920,878 ns/op median — note this existing series reuses one recipe across iterations (weights/sampler advance), so it is a steady-state throughput signal, not a fresh-init epoch time; the time-to-target benchmarks above are the fresh-init measurements.

## 4. Checkpoint overhead (fresh medians)

Training checkpoint (100,100 float32 params, ≈0.37 MiB file): save 5,695,867 ns/op; load+restore 1,950,760 ns/op. Against measured epoch costs that is:

- vs MLP epoch (≈0.96 ms from the 2-epoch op): save ≈ 5.9× one epoch — checkpointing every epoch would dominate MLP training time on this fixture; checkpoint intervals must be ≫1 epoch for small models here.
- vs Transformer epoch (≈13.5 ms): save ≈ 42% of an epoch; load+restore ≈ 14%.

Distributed checkpoint (existing series, fresh): save 100k params ≈3.69 ms, load ≈1.29 ms medians; dead-worker recovery remains in the same series. These are loopback/single-host numbers; storage-backed rates will differ.

## 5. Distributed composition (single-process vs distributed)

Fresh loopback medians: TCP round trip 64 B ≈35.2 µs, 4 KiB ≈42.8 µs, 256 KiB ≈208 µs; two-worker all-reduce of 1024 float64 (8 KiB/direction) ≈88.3 µs per collective. Composed against the transformer fixture (compute-only epoch 12.887 ms over 3 batches ≈4.3 ms/step), one all-reduce per step adds ≈2% — loopback only; cross-machine latency/bandwidth will dominate differently and is not measured.

Opt-in multi-process scaling (fresh run, `GOTORCH_DISTRIBUTED_SCALING=1`, fixed total compute, 8 steps, one 8 KiB all-reduce per step): world=1 elapsed 798.6 ms (efficiency 1.0000); world=2 elapsed 401.0 ms, sync 1.93 ms, efficiency 0.9959; world=4 elapsed 211.9 ms, sync 6.89 ms, efficiency 0.9423. Declared gap: there is still no end-to-end benchmark that trains a recipe under a real multi-process distributed trainer and reports time-to-target-quality under distribution; the evidence chain is transport cost + all-reduce cost + this synthetic scaling harness + single-process quality gates. A distributed time-to-target benchmark belongs with whichever workstream first wires recipe training into the distributed runtime.

## 6. Commands run and raw evidence

Host: Windows AMD64, AMD Ryzen 5 5600G (12 logical), Go 1.27.4 windows/amd64, local default environment. Raw outputs retained locally for this session: `t12_3_target.txt`, `t12_3_existing.txt`, `t12_3_dist.txt` under the session temp directory. The temporary pilot benchmark used to select targets was deleted after its numbers were recorded in section 2.

```powershell
go test ./src/training -run '^$' -bench 'Benchmark(MLP|Transformer)TimeToTargetLoss' -benchtime=100ms -count=3 -benchmem
go test ./src/training -run '^$' -bench 'BenchmarkMLPRecipeTrain|BenchmarkTransformerRecipe|BenchmarkCollectSFTSamplesDataOnly|BenchmarkTrainingCheckpoint' -benchtime=200ms -count=3 -benchmem
go test ./src/distributed -run '^$' -bench 'BenchmarkTCPTransport|BenchmarkDistributedCheckpoint|BenchmarkRecoverFromDeadWorker' -benchtime=200ms -count=3 -benchmem
$env:GOTORCH_DISTRIBUTED_SCALING='1'; go test ./src/distributed -run TestMeasureMultiProcessScaling -count=1 -v
go test ./src/training -count=1
go vet ./src/training
```

## 7. T12.3 checklist status

- [x] Benchmark training step, epoch, time-to-target-metric, samples/tokens per second, memory, and checkpoint overhead. (Epoch/throughput/checkpoint series pre-existing and re-measured; time-to-target added with fresh-init fixtures; step is covered inside epoch measurements as declared.)
- [x] Use identical model weights, initialization, dataset split, batch size, precision, optimizer, and seeds. (Section 2 declaration table + exact-equality determinism gate before timing.)
- [x] Measure data wait and compute separately. (End-to-end / compute-only / data-only trio, section 3.)
- [x] Compare single-process and distributed runs with communication overhead. (Section 5 composition: per-step all-reduce cost vs step compute, plus multi-process scaling efficiency; loopback-only limitation declared, no multi-host claim.)
- [x] Include convergence/quality metrics, not throughput alone. (`epochs-to-target` + `final-loss` reported on every time-to-target run; targets justified from measured trajectories.)

Acceptance met: the new speed numbers (time-to-target) are valid only because both sides of any future comparison using them must pass the same gates — identical fresh initialization (exact-loss determinism check), identical data/optimizer/precision configuration, and the same loss target reached within the epoch budget, with final loss reported alongside wall time.
