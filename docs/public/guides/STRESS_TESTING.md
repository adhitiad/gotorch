# Stress and resource leak testing

Stress tests are explicit, bounded checks for resource ownership and concurrent shutdown. They are not part of the normal unit-test run because they intentionally repeat work many times.

## Running the checks

```bash
GOTORCH_STRESS_ITERATIONS=20000 go test -tags=stress -count=1 -timeout 30m \
  ./src/distributed ./src/memory ./src/scheduler
```

On PowerShell, set the variable first:

```powershell
$env:GOTORCH_STRESS_ITERATIONS = '20000'
go test -tags=stress -count=1 -timeout 30m ./src/distributed ./src/memory ./src/scheduler
```

The `Makefile` wrapper is `make stress`; override `STRESS_ITERATIONS` to change the workload.

## Covered invariants

| Package | Workload | Leak signal |
|---|---|---|
| `src/memory` | Repeated pool allocation, retained handles and release in alternating order; arena allocation, release and reset | Active buffers, active bytes and cached bytes must return to zero or stay within the configured cache bound; close must clear cached buffers |
| `src/scheduler` | Repeated bounded submit-and-wait cycles followed by close | Submitted and completed counts must match; queue, running count and worker goroutines must return to baseline |
| `src/distributed` | Concurrent send, receive and repeated close of the in-memory transport; message encode/decode churn; canceled collectives | All goroutines must return after close; transport must reject later operations; collective pending, result and wait maps must be empty |

`GOTORCH_STRESS_ITERATIONS` controls repeated operations. Some packages derive a smaller cycle count when one iteration would be too fine-grained, so the wall-clock duration stays bounded.

## Design rules

- Every resource owner has a close path and the tests verify the state after that path runs.
- Concurrency uses fixed goroutine counts and finite loops; there is no goroutine-per-element fan-out.
- Goroutine checks poll a short deadline after explicit close. They verify cleanup, not a specific execution time.
- The tests use only in-memory transports. No network listener or external service is started.

A scheduled workflow runs the same checks on Windows AMD64, Linux AMD64 and Linux ARM64. See [Testing and benchmarks](TESTING_BENCHMARKS.md) and [Performance baselines](PERFORMANCE_BASELINES.md).
