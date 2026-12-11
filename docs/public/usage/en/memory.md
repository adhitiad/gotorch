# `memory` package

> Status: `Implemented` · Import: `github.com/adhitiad/gotorch/src/memory`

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
	fmt.Println(handle.Size, pool.Stats)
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
	fmt.Println(scratch.Size, arena.Stats)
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
	fmt.Println(workspace.Stats)
}
```

## Contracts

- `Pool` is a deterministic `storage.Allocator`; bytes are zeroed before reuse.
- `Arena.Reset` and `Arena.Close` reject the operation when live handles remain (`ErrArenaLive`).
- A failed `Workspace.Close` leaves the workspace open so it can be retried.
- Statistics include active, allocated, cached, and peak bytes. `PoolConfig` limits may mean unlimited when zero.
- Errors: `ErrArenaClosed`, `ErrArenaFull`, `ErrArenaLive`, `ErrMemoryLimit`, `ErrPoolClosed`, `ErrWorkspaceClosed`, `ErrWorkspaceDuplicate`, `ErrWorkspaceMissing`.
- With `PoolConfig.Budget` (or arena/workspace `Budget`), allocations are admitted against a shared `memory.Budget`: pool active allocations reserve before taking the pool lock, arena capacity is reserved in full at creation and released on `Close`, and partial bounded grants are rejected rather than under-accounted. `PoolStats`/`ArenaStats` expose the budget snapshot when configured.

- Activation budgeting: `BudgetAllocator` reserves each allocation from a
  `Budget` (category `activations` by default) and releases it when the
  last storage handle closes. `nn.Context` created with
  `NewContextWithBudget` routes op outputs, tape snapshots, and direct
  `Context.NewTensor` allocations through it; pass
  `Context.BackwardContext` to `Tape.Backward` to budget gradient
  tensors the same way. Primitive autograd arithmetic temporaries
  remain heap (see MEMORY_MODEL).

## Limitations

- Arena/workspace budget policies must not be `queue` at construction (there is no caller context there); pool budget queue waits happen before the pool lock is taken so releases cannot deadlock.
- Budget queue waiters are unbounded unless `BudgetConfig.MaxWaiters` is set; set it for budgets exposed to untrusted callers.
- Arenas do not grow automatically; capacity must be chosen at construction.
- The pool does not defragment or coalesce blocks.

## See also

- [`storage` package](storage.md) · [`scheduler` package](scheduler.md)
- [Memory model](../../guides/MEMORY_MODEL.md)
