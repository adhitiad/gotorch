# `memory` 包

> 状态：`Implemented（已实现）` · 导入路径：`github.com/adhitiad/gotorch/src/memory`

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

## 契约

- `Pool` 是确定性的 `storage.Allocator`；字节在复用前会清零。
- 仍有存活 handle 时，`Arena.Reset` 和 `Arena.Close` 会拒绝操作（`ErrArenaLive`）。
- `Workspace.Close` 失败后 workspace 仍保持打开，以便重试。
- 统计包括活跃字节、已分配字节、缓存字节和峰值。`PoolConfig` 的限制为零时表示无限制。
- 错误：`ErrArenaClosed`、`ErrArenaFull`、`ErrArenaLive`、`ErrMemoryLimit`、`ErrPoolClosed`、`ErrWorkspaceClosed`、`ErrWorkspaceDuplicate`、`ErrWorkspaceMissing`。
- 使用 `PoolConfig.Budget`（或 arena/workspace 的 `Budget`）时，分配会针对共享的 `memory.Budget` 进行准入：pool 的活动分配在获取 pool 锁之前预留，arena 容量在构造时全额预留并在 `Close` 时释放，部分 bounded 授权会被拒绝而不是少记账。配置时 `PoolStats`/`ArenaStats` 会公开预算快照。

- 激活预算：`BudgetAllocator` 从 `Budget` 为每次分配预留（默认类别 `activations`），并在最后一个存储句柄关闭时释放。由 `NewContextWithBudget` 创建的 `nn.Context` 将算子输出、tape 快照与直接的 `Context.NewTensor` 分配经此路由；将 `Context.BackwardContext` 传给 `Tape.Backward` 可对梯度张量同样施加预算。原始 autograd 算术的临时数据仍为堆分配（见 MEMORY_MODEL）。

## 限制

- arena/workspace 的预算策略在构造时不能使用 `queue`（那里没有调用方上下文）；pool 的预算排队发生在取 pool 锁之前，因此释放不会死锁。
- 预算队列的等待者数量在未设置 `BudgetConfig.MaxWaiters` 时无上限；对暴露给不可信调用方的预算请设置该值。
- arena 不会自动增长；容量必须在构造时选定。
- pool 不做碎片整理或块合并。

## 参见

- [`storage` 包](storage.md) · [`scheduler` 包](scheduler.md)
- [内存模型](../../guides/MEMORY_MODEL.md)
