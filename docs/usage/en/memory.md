# `memory` package

> Status: `Implemented` · Import: `github.com/adhitiad/gotorch/src/memory` · Phase: P4

## Summary

`memory` provides `Pool` (an allocator with caching and byte limits), `Arena` with fixed capacity, and `Workspace` that manages several named arenas. Every allocation produces `storage.Storage` with explicit ownership.

## Usage

```go
package main

import (
	"context"
	"fmt"

	"github.com/adhitiad/gotorch/src/memory"
)

func main() {
	ctx := context.Background()

	pool, err := memory.NewPool(memory.DefaultPoolConfig())
	if err != nil {
		panic(err)
	}
	defer pool.Close()

	handle, err := pool.Allocate(ctx, 1024)
	if err != nil {
		panic(err)
	}
	fmt.Println(handle.Size(), pool.Stats())
	if err := handle.Release(); err != nil {
		panic(err)
	}

	arena, err := memory.NewArena(4096)
	if err != nil {
		panic(err)
	}
	defer arena.Close()

	scratch, err := arena.Allocate(ctx, 64)
	if err != nil {
		panic(err)
	}
	fmt.Println(scratch.Size(), arena.Stats())
	if err := scratch.Release(); err != nil {
		panic(err)
	}
	if err := arena.Reset(); err != nil {
		panic(err)
	}

	workspace := memory.NewWorkspace()
	defer workspace.Close()
	if _, err := workspace.Add("tmp", 2048); err != nil {
		panic(err)
	}
	fmt.Println(workspace.Stats())
}
```

## Contracts

- `Pool` is a deterministic `storage.Allocator`; bytes are zeroed before reuse.
- `Arena.Reset()` and `Arena.Close()` reject the operation when live handles remain (`ErrArenaLive`).
- A failed `Workspace.Close()` leaves the workspace open so it can be retried.
- Statistics include active, allocated, cached, and peak bytes. `PoolConfig` limits may mean unlimited when zero.
- Errors: `ErrArenaClosed`, `ErrArenaFull`, `ErrArenaLive`, `ErrMemoryLimit`, `ErrPoolClosed`, `ErrWorkspaceClosed`, `ErrWorkspaceDuplicate`, `ErrWorkspaceMissing`.

## Limitations

- Arenas do not grow automatically; capacity must be chosen at construction.
- The pool does not defragment or coalesce blocks.

## See also

- [`storage` package](storage.md) · [`scheduler` package](scheduler.md)
- [Memory model](../../MEMORY_MODEL.md)
