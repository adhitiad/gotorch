# `quota` 包

> 状态：`Experimental（实验）` · 导入路径：`github.com/adhitiad/gotorch/src/quota`

## 概述

quota 包通过事务性的多维度预留执行按租户划分的资源预算，覆盖：请求、并发、token、队列、内存字节、映射字节、KV 缓存字节、文档与工具调用。限制可组合在途 gauge、固定窗口与令牌桶。租户始终来自上下文中的已认证 principal。

## 用法

```go
package main

import (
	"context"
	"fmt"
	"time"

	"github.com/adhitiad/gotorch/src/identity"
	"github.com/adhitiad/gotorch/src/quota"
)

func main() {
	manager, err := quota.NewManager(quota.Config{
		Default: quota.Budget{Limits: map[quota.Dimension]quota.DimensionLimit{
			quota.DimensionRequests:    {WindowLimit: 100, Window: time.Minute},
			quota.DimensionConcurrency: {MaxInFlight: 8},
		}},
	})
	if err != nil {
		panic(err)
	}
	p := identity.Principal{
		Kind:       identity.PrincipalClient,
		ID:         "key-1",
		TenantID:   "tenant-a",
		AuthMethod: identity.AuthAPIKey,
	}
	ctx, err := identity.WithPrincipal(context.Background(), p)
	if err != nil {
		panic(err)
	}
	res, err := manager.Reserve(ctx, map[quota.Dimension]int64{
		quota.DimensionRequests:    1,
		quota.DimensionConcurrency: 1,
	}, quota.ReserveOptions{IdempotencyKey: "req-1"})
	if err != nil {
		panic(err)
	}
	defer res.Release()
	fmt.Println(manager.Usage("tenant-a").Gauge[quota.DimensionConcurrency]) // 1
}
```

## 契约

- 预留跨维度原子化：任一维度超限时，所有维度都不计费。
- Gauge 成本在 `Release` 或租约到期时返还。窗口与令牌桶消费保留至窗口结束，因此重试不能重放同一额度。
- 同一租户复用 idempotency key 将返回同一预留，且不重复计费窗口与速率维度；同一 key 配不同成本或不同 bypass 选项会被拒绝。
- 拒绝时返回 `*quota.ExceededError`，包含维度、限额与重试指引。它同时匹配 `quota.ErrQuotaExceeded` 与 `errs.ErrResourceExhausted`。
- `BypassLimits`（操作员覆盖）fail-closed：必须配置 authz 引擎并允许 quota override 动作，绕过的成本仍记录在 `Usage` 中。
- `WithReservation` 在被包裹函数返回、失败或上下文取消时释放预留。`ReserveMemory` 以事务方式把租户内存字节预算与全局内存预算组合起来。

## 限制

- 实验性质：当配置了 quota 管理器且上下文中存在已认证 principal 时，inference scheduler 会执行预算；gateway HTTP 请求仍使用 gateway 的 tenant limiter。空的默认预算表示无限制，必须由操作员有意选择。
- 状态为每个 `Manager` 实例的内存状态。跨多进程执行同一预算需要在集成层使用共享后端。

## 参见

- [`identity` 包](identity.md) · [`authz` 包](authz.md) · [`memory` 包](memory.md)
