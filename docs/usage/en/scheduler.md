# `scheduler` package

> Status: `Implemented` · Import: `github.com/adhitiad/gotorch/src/scheduler` · Phase: P4

## Summary

The scheduler runs tasks on a fixed-size worker pool with a bounded queue. It provides `Submit`, `TrySubmit`, `SubmitWait`, `Future`, and `ParallelFor` with cancellation and panic containment.

## Usage

```go
package main

import (
	"context"
	"fmt"

	"github.com/adhitiad/gotorch/src/scheduler"
)

func main() {
	ctx := context.Background()
	config := scheduler.DefaultConfig()
	config.Workers = 2
	config.Queue = 8

	s, err := scheduler.New(config)
	if err != nil {
		panic(err)
	}
	defer s.Close(ctx)

	future, err := s.Submit(ctx, func(ctx context.Context) error {
		fmt.Println("tugas tunggal")
		return nil
	})
	if err != nil {
		panic(err)
	}
	if err := future.Wait(ctx); err != nil {
		panic(err)
	}

	err = s.ParallelFor(ctx, 10, 2, func(ctx context.Context, start, end int) error {
		fmt.Println("chunk", start, end)
		return nil
	})
	if err != nil {
		panic(err)
	}

	policy := s.Policy(4)
	fmt.Println(s.Workers(), policy.EffectiveBLASThreads(), s.Stats())
}
```

## Contracts

- Worker count and queue capacity are always bounded; `TrySubmit` returns `scheduler.ErrQueueFull` instead of waiting.
- `Future.Wait(ctx)` honors caller cancellation. `Close(ctx)` is idempotent and stops the workers.
- A panicking task is converted into `PanicError` and does not kill the worker. Errors from multiple chunks are combined.
- Submitting or calling `ParallelFor` from within a worker context runs inline to prevent starvation and deadlock.
- `Policy` uses the formula `min(BLASThreads, max(1, GOMAXPROCS/GoWorkers))`, aligned with `compute.ExecutionPolicy`.

## Limitations

- No task priorities, per-task deadline scheduling, or GPU execution.
- `OnError` is an observation hook; do not use it to change execution decisions.

## See also

- [`compute` package](compute.md) · [`memory` package](memory.md)
- [Memory model](../../MEMORY_MODEL.md)
