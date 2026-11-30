# `runtime` 包

> 状态：`Implemented（已实现）` · 导入路径：`github.com/adhitiad/gotorch/src/runtime` · 阶段：P0

## 概述

`runtime.Manager` 通过明确的 `Start`/`Stop` 和逆序关闭来协调组件生命周期。它是生命周期契约，不是 kernel 执行调度器。

## 用法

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

## 契约

- `Component.Start` 必须在返回错误前清理自己已完成的部分工作。
- 如果发生失败，`Manager.Start` 会停止已成功启动的组件（回滚）。
- `Manager.Close` 按与 `Start` 相反的顺序调用 `Stop`，并遵循 `context.Context`。
- `State()` 报告生命周期位置；其 `String()` 值可用于日志。

## 限制

- `Manager` 不调度任务，也没有健康检查或热重载。
- 组件必须保证在启动失败后调用 `Stop` 是安全的。

## 参见

- [`scheduler` 包](scheduler.md)
- [架构说明](../../ARCHITECTURE.md)
