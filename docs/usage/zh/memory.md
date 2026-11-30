# `memory` 包

> 状态：`Implemented（已实现）` · 导入路径：`github.com/adhitiad/gotorch/src/memory` · 阶段：P4

## 概述

`memory` 提供 `Pool`（带缓存和字节上限的分配器）、容量固定的 `Arena`，以及管理多个具名 arena 的 `Workspace`。所有分配都生成具有明确所有权的 `storage.Storage`。

## 用法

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

## 契约

- `Pool` 是确定性的 `storage.Allocator`；字节在复用前会清零。
- 仍有存活 handle 时，`Arena.Reset()` 和 `Arena.Close()` 会拒绝操作（`ErrArenaLive`）。
- `Workspace.Close()` 失败后 workspace 仍保持打开，以便重试。
- 统计包括活跃字节、已分配字节、缓存字节和峰值。`PoolConfig` 的限制为零时表示无限制。
- 错误：`ErrArenaClosed`、`ErrArenaFull`、`ErrArenaLive`、`ErrMemoryLimit`、`ErrPoolClosed`、`ErrWorkspaceClosed`、`ErrWorkspaceDuplicate`、`ErrWorkspaceMissing`。

## 限制

- arena 不会自动增长；容量必须在构造时选定。
- pool 不做碎片整理或块合并。

## 参见

- [`storage` 包](storage.md) · [`scheduler` 包](scheduler.md)
- [内存模型](../../MEMORY_MODEL.md)
