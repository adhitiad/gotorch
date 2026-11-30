# `inference` package

> Status: `Implemented` · Import: `github.com/adhitiad/gotorch/src/inference` · Phase: P8

## Summary

`inference` provides a session lifecycle for serving requests concurrently with a bounded worker pool. `Session` handles one request at a time and `BatchSession` handles requests combined by `BatchInferFunc`.

## Usage

```go
package main

import (
	"context"
	"errors"
	"fmt"

	"github.com/adhitiad/gotorch/src/inference"
)

func main() {
	ctx := context.Background()

	session, err := inference.NewSession(2, 4, func(ctx context.Context, input any) (any, error) {
		value, ok := input.(int)
		if !ok {
			return nil, errors.New("input bukan int")
		}
		return value * value, nil
	})
	if err != nil {
		panic(err)
	}
	if err := session.Start(ctx); err != nil {
		panic(err)
	}
	defer session.Close()

	results, err := session.Submit(ctx, 7)
	if err != nil {
		panic(err)
	}
	result := <-results
	fmt.Println(result.ID, result.Data, result.Err)
	fmt.Println(session.Status(), session.IsRunning(), session.Stats())

	if err := session.Stop(); err != nil {
		panic(err)
	}

	config := inference.DefaultBatchConfig()
	if err := config.Validate(); err != nil {
		panic(err)
	}
	batch, err := inference.NewBatchSession(config, func(ctx context.Context, requests []inference.BatchRequest) (inference.BatchResult, error) {
		return inference.BatchResult{}, nil
	})
	if err != nil {
		panic(err)
	}
	defer batch.Close()
	fmt.Println(batch.Status())
}
```

## Contracts

- `NewSession(maxWorkers, maxQueue, infer)` rejects invalid worker counts or queue capacities.
- `Start(ctx)` must be called before `Submit`; `Stop()` and `Close()` are idempotent.
- `Submit` returns a result channel; the caller must read the channel or cancel `ctx`.
- `InferFunc` runs on a fixed worker pool. Errors from the function are delivered through `Result.Err`, not via panic.
- `BatchSession` combines multiple requests into one `BatchInferFunc` call according to `BatchConfig`.

## Limitations

- Sessions do not load models or perform tokenization; both are the responsibility of the injected `infer`/`batchInfer`.
- Result channels are not buffered without bound; capacity follows `maxQueue`.
- No request prioritization, per-request timeouts, or built-in latency metrics yet.

## See also

- [`generation` package](generation.md)
- [`training` package](training.md)
- [`cmd/inference` example](cmd-inference.md)
