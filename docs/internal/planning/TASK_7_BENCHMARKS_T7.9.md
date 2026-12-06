# TASK_7 — Benchmark evidence T7.9

> **Purpose:** reproducible performance evidence for the training/distributed support rows: samples/tokens per second, time-to-train, memory (`-benchmem`), communication overhead, scaling efficiency, and checkpoint recovery time — with compute, data-wait, and communication time separated. Numbers are single-host samples for regression comparison on this machine, not capacity guarantees for other hardware.

## Environment snapshot (2026-12-06)

| Field | Value |
|---|---|
| OS | Microsoft Windows 11 Pro for Workstations (windows/amd64) |
| CPU | AMD Ryzen 5 5600G with Radeon Graphics, 12 logical processors (`-12` suffix, GOMAXPROCS default) |
| RAM | 16 GB |
| Go | go1.27.4 windows/amd64, no build tags, pure-Go paths |
| Method | `go test -run '^$' -bench ... -benchmem`, medians of 5 runs (`-count=5`) unless noted; `B/op` is heap allocation per operation from `-benchmem`, not process peak RSS |

Race evidence: after installing WinLibs GCC 16.2.0 (UCRT) locally, the full `go test -race ./...` passes on this host (it caught and we fixed one `Member()` pointer-escape race — see the security audit addendum); the Linux CI race job remains the cross-platform authority. Benchmarks themselves are pure Go and run identically on CI (Linux AMD64 smoke step, `-benchtime=100ms`).

## Commands

```bash
go test ./src/training/ -run '^$' -bench 'BenchmarkMLPRecipeTrain|BenchmarkTransformerRecipe|BenchmarkCollectSFTSamplesDataOnly|BenchmarkTrainingCheckpoint' -benchmem -benchtime=1s -count=5
go test ./src/distributed/ -run '^$' -bench 'BenchmarkTCPTransportRoundTrip|BenchmarkTCPTransportAllReduceTwoWorkers' -benchmem -benchtime=300ms -count=5
go test ./src/distributed/ -run '^$' -bench 'BenchmarkDistributedCheckpointSave|BenchmarkDistributedCheckpointLoad|BenchmarkRecoverFromDeadWorker' -benchmem -benchtime=300ms -count=5
go test ./src/data/ -run '^$' -bench 'BenchmarkDataLoaderThroughput' -benchmem -benchtime=500ms -count=3
GOTORCH_DISTRIBUTED_SCALING=1 go test ./src/distributed/ -run '^TestMeasureMultiProcessScaling$' -v -count=1
```

## Training throughput and time-to-train (medians)

Fixture: MLP = 8 samples/epoch, 2 epochs per op. Transformer = 6 samples, sequence 4 (3 input + 1 target), 1 epoch per op, tiny float32 decoder-only model (vocab 8, hidden 16, 1 layer).

| Benchmark | ns/op (median) | samples/s | tokens/s | B/op | allocs/op |
|---|---:|---:|---:|---:|---:|
| `BenchmarkMLPRecipeTrain` | 14.53 ms | 1,101 | — | 5.65 MB | 7,598 |
| `BenchmarkTransformerRecipeTrainEndToEnd` | 36.96 ms | 162 | 649 | 20.8 MB | 90,341 |
| `BenchmarkTransformerRecipeTrainComputeOnly` | 36.24 ms | 166 | 662 | 21.0 MB | 90,298 |
| `BenchmarkCollectSFTSamplesDataOnly` | 18.4 µs | 325,643 | 1,302,571 | 4,593 B | 59 |

Time-to-train derived: MLP ≈ 7.27 ms/epoch (14.53 ms for 2 epochs); transformer ≈ 37.0 ms/epoch end-to-end on this fixture. These are tiny-fixture throughputs for regression comparison, not language-model training rates.

### Phase separation: compute vs data wait

On the identical transformer fixture: data-only collection costs 18.4 µs/op (0.05% of the 37.0 ms end-to-end op), compute-only is 36.2 ms, end-to-end is 37.0 ms — compute-only and end-to-end agree within run-to-run noise, so for this in-memory dataset data wait is negligible and model/trainer compute dominates. The separation method (data-only benchmark, compute-only benchmark with pre-collected samples, end-to-end benchmark) is the deliverable: on storage-backed datasets, re-run the same three benchmarks and read data wait as end-to-end minus compute-only. The `src/data` loader benchmark (median 42.5 µs/op, 69 allocs/op) gives the raw loader iteration cost on its own fixture.

## Checkpoint save / recovery time (medians)

Training checkpoint v3, model state of 100,100 float32 parameters (file ≈ 0.373 MiB):

| Benchmark | Median | Throughput | B/op | allocs/op |
|---|---:|---:|---:|---:|
| `BenchmarkTrainingCheckpointSave` (marshal + temp write + sync + rename) | 3.47 ms | 110 MiB/s | 1.61 MB | 32 |
| `BenchmarkTrainingCheckpointLoadRestore` (read + checksum + parse + `LoadStateDict`) | 1.92 ms | 199 MiB/s | 3.36 MB | 131 |

Distributed checkpoint (existing benchmarks, re-run 2026-12-06):

| Workload | Parameters | Median | B/op |
|---|---:|---:|---:|
| Atomic checkpoint save | 1,000 | 2.00 ms | 13.2 KiB |
| Atomic checkpoint save | 100,000 | 4.59 ms | 1.09 MiB |
| Checkpoint load | 1,000 | 0.108 ms | 17.4 KiB |
| Checkpoint load | 100,000 | 1.68 ms | 1.49 MiB |
| Recover dead worker checkpoint | 10,000 | 0.358 ms | 182 KiB |

Recovery time for a training run is load+restore (1.92 ms at this scale) plus process/optimizer reconstruction outside the benchmark; distributed recovery adds manifest validation, covered by the load benchmarks.

## Communication overhead (loopback TCP, medians)

| Workload | Payload | Median | B/op | allocs/op |
|---|---|---:|---:|---:|
| TCP round trip | 64 B | 34.5 µs | 609 B | 10 |
| TCP round trip | 4 KiB | 45.9 µs | 18.4 KiB | 10 |
| TCP round trip | 256 KiB | 333.6 µs | 1.02 MiB | 12 |
| Two-worker all-reduce | 1024 float64 (8 KiB each direction) | 111.2 µs | 71.9 KiB | 20 |

Round trip = one `Send` + one `Recv` on loopback (framing, allocation, goroutine handoff included). The all-reduce row is the per-step synchronization cost shape used by the scaling measurement.

## Scaling efficiency (strong scaling, loopback processes)

Fixed total compute, 8 steps, one 1024-element float64 all-reduce per step, median of 3 runs (fresh run 2026-12-06):

| Workers | Slowest worker elapsed | Sync time | Efficiency |
|---:|---:|---:|---:|
| 1 | 805.2 ms | 0 | 1.0000 |
| 2 | 404.4 ms | 4.0 ms | 0.9954 |
| 4 | 204.8 ms | 2.5 ms | 0.9830 |

Efficiency = T1 / (N × TN). Sync time is reported separately from compute by the measurement harness itself, which is the communication-vs-compute separation for the distributed path. Loopback only: these numbers say nothing about cross-machine latency, bandwidth, packet loss, or heterogeneous hardware (see limitations).

## Limitations of this evidence

- Single host (Windows AMD64), loopback TCP only; no multi-host measurement exists and none is claimed.
- Fixtures are tiny (MLP 8 samples; transformer hidden 16, seq 4; 100k-parameter checkpoints). Throughput scales with fixture size — re-run on the target workload.
- Run-to-run variance is real (e.g. MLP ns/op drifted upward across the five counts); medians damp but do not remove it. Compare before/after changes on the same host/load conditions.
- `B/op`/allocs/op measure Go heap allocation per operation, not peak RSS or device memory.
- CI runs the benchmarks only as a compile/smoke check (Linux AMD64, 100 ms); published numbers are never taken from CI runners.

**Coverage:** samples/s + tokens/s + time-to-train (training tables), memory (B/op, allocs/op columns), communication overhead (transport table), scaling efficiency (strong-scaling table), recovery time (checkpoint tables), compute/data/communication separation (phase tables + harness-reported sync time). Security evidence is the companion audit in `TASK_7_SECURITY_AUDIT_T7.9.md`; the public support/evidence matrix is in `DISTRIBUTED.md`.
