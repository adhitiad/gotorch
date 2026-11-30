# `scheduler` 包

> 状态：`Implemented（已实现）` · 导入路径：`github.com/adhitiad/gotorch/src/scheduler` · 阶段：P4

## 概述

调度器在固定大小的 worker pool 上以有限队列执行任务。提供 `Submit`、`TrySubmit`、`SubmitWait`、`Future` 和 `ParallelFor`，支持取消与 panic 隔离。

## 用法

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

## 契约

- worker 数量和队列容量始终有界；`TrySubmit` 不等待，而是返回 `scheduler.ErrQueueFull`。
- `Future.Wait(ctx)` 遵循调用方的取消。`Close(ctx)` 是幂等的，并停止 worker。
- panic 的任务会转换为 `PanicError`，不会杀死 worker。多个 chunk 的错误会被合并。
- 从 worker context 内部提交任务或调用 `ParallelFor` 时会内联执行，以避免饥饿和死锁。
- `Policy` 使用 `min(BLASThreads, max(1, GOMAXPROCS/GoWorkers))` 公式，与 `compute.ExecutionPolicy` 一致。

## 限制

- 没有任务优先级、按任务 deadline 调度或 GPU 执行。
- `OnError` 是观测钩子；不要用它改变执行决策。

## 参见

- [`compute` 包](compute.md) · [`memory` 包](memory.md)
- [内存模型](../../MEMORY_MODEL.md)
