# Profiler contract

## Static plans

`profiler.Plan(plan, memoryPlan)` builds a bounded static report from a non-nil `compiler.ExecutionPlan`. Steps remain in execution order; values and problem codes are sorted. A nil plan returns an empty report and `errs.ErrInvalidArgument`.

## Reports

Each step and value report records dtype, shape, estimated bytes, allocator slot and live range where available. Byte estimates use checked multiplication. Reports carry closed problem codes: `plan_truncated`, `memory_estimate`, `memory_unavailable`, `backend_name_unavailable` and `sequential_timing`.

## Execution decorator

`profiler.NewExecutor` wraps any `compiler.Executor`. `Execute` records one duration and optional allocator snapshots, then delegates without changing inputs, outputs, errors or context behavior. `Report` returns a defensive copy with summed durations and recorded failures.

## Verification

```bash
go test ./src/profiler ./cmd/gotorch -count=1
```