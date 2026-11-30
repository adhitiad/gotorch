# `distributed` 包

> 状态：`Implemented（已实现）` · 导入路径：`github.com/adhitiad/gotorch/src/distributed` · 阶段：P0 + P10

## 概述

`distributed` 提供 run/worker 身份、成员关系、资源限制、传输与 collective、DDP、state 分片以及分布式 checkpoint。本地操作不使用网络；分布式路径是显式的。

## 用法

```go
package main

import (
	"fmt"

	"github.com/adhitiad/gotorch/src/distributed"
)

func main() {
	id := distributed.Identity{
		RunID:     "run-42",
		WorkerID:  "worker-0",
		Rank:      0,
		WorldSize: 2,
		Epoch:     1,
	}
	if err := id.Validate(); err != nil {
		panic(err)
	}

	world := distributed.WorldID{RunID: distributed.RunID("run-42"), Epoch: 1, WorldSize: 2}
	membership := distributed.NewMembership(world)
	added, err := membership.Register(id)
	if err != nil {
		panic(err)
	}
	fmt.Println(added, membership.Len(), membership.Version())

	limits := distributed.DefaultResourceLimits()
	fmt.Println(limits.Validate(), distributed.MaxMessageSize)

	ranges, err := distributed.ShardRanges(distributed.ShardLayoutContiguous, 2, 10)
	if err != nil {
		panic(err)
	}
	fmt.Println(ranges)
}
```

## 契约

- `Identity` 是 `(RunID, WorkerID, rank, worldSize, epoch)` 组合；`Validate()` 会用 `errs.ErrInvalidDistributedID` 拒绝空值或不一致的值。
- `Membership` 每次变更都会记录版本；`Snapshot()` 返回标识，使变更不会破坏迭代。
- `ResourceLimits` 限制消息/张量大小、rank 数量和超时时间。`IsResourceLimit` 可识别 `ResourceLimitError`。
- collective（`Broadcast`、`AllReduce`、`AllGather`、`ReduceScatter`）使用 `CollectiveEngine`，带有显式的 rank/worldSize，并用 `context.Context` 控制 deadline。
- 生产路径必须对 peer 和消息进行认证；`NoopAuthenticator` 和 `NoopTransport` 仅用于测试。
- checkpoint 可附带 manifest 写入（`SaveWithManifest`），恢复时进行校验（`ValidateForResume`）。

## 限制

- 本包没有生产可用的 TCP 传输；只有 `Transport` 契约和用于测试的 no-op 实现。
- 参数分片仍是实验性功能，必须配置 gathering 上限（`ShardRecoveryLimits`）。
- 本地操作不得静默使用网络。

## 参见

- [分布式指南](../../DISTRIBUTED.md)
- [`training` 包](training.md) · [`data` 包](data.md)
