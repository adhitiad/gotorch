# `runtime` package

> Status: `Implemented` · Import: `github.com/adhitiad/gotorch/src/runtime` · Phase: P0

## Summary

`runtime.Manager` coordinates component lifecycles with explicit `Start`/`Stop` and reverse-order shutdown. This is a lifecycle contract, not a kernel execution scheduler.

## Usage

```go
package main

import (
	"context"
	"fmt"

	"github.com/adhitiad/gotorch/src/runtime"
)

type comp struct{ name string }

func (c comp) Name() string                        { return c.name }
func (c comp) Start(ctx context.Context) error     { fmt.Println("start", c.name); return nil }
func (c comp) Stop(ctx context.Context) error      { fmt.Println("stop", c.name); return nil }

func main() {
	ctx := context.Background()
	manager, err := runtime.NewManager(comp{"scheduler"}, comp{"memory"})
	if err != nil {
		panic(err)
	}
	if err := manager.Start(ctx); err != nil {
		panic(err)
	}
	fmt.Println(manager.State())
	if err := manager.Close(ctx); err != nil {
		panic(err)
	}
	fmt.Println(manager.State())
}
```

## Contracts

- `Component.Start` must clean up its own partial work before returning an error.
- `Manager.Start` stops components that started successfully if a failure occurs (rollback).
- `Manager.Close` calls `Stop` in reverse order relative to `Start` and honors `context.Context`.
- `State()` reports the lifecycle position; its `String()` value is available for logging.

## Limitations

- `Manager` does not schedule tasks and has no health checks or hot reload.
- Components must be safe if `Stop` is called after a failed start.

## See also

- [`scheduler` package](scheduler.md)
- [Architecture](../../ARCHITECTURE.md)
