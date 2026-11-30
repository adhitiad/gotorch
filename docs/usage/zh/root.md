# 根包 `gotorch`

> 状态：`Implemented（已实现）` · 导入路径：`github.com/adhitiad/gotorch` · 阶段：P0（门面）

## 概述

模块根包只包含 `Version` 常量。全部框架实现位于 `github.com/adhitiad/gotorch/src/...` 下。保留该门面是为了让旧 import 继续可用。

## 用法

```go
package main

import (
	"fmt"

	gotorch "github.com/adhitiad/gotorch"
)

func main() {
	fmt.Println(gotorch.Version) // 0.1.0-alpha.1
}
```

## 契约

- `Version` 是当前所用 commit 的源码版本，不代表 API 兼容性保证。项目仍为 1.0 之前版本。
- 不要向根包添加 tensor 实现、kernel 或应用 wiring。新的包应放在 `src/<nama>/` 下。
- 要使用框架能力，请导入相应的 `src/` 包，例如 `src/tensor`。

## 限制

- 门面中没有 tensor 操作、autograd 或模型 I/O。
- 版本常量不会在运行时读取 `go.mod` 或构建元数据。

## 参见

- [包索引](README.md)
- [`gotorch.go`](../../../gotorch.go)
- [仓库布局](../../TASK.md#2-repository-layout-and-source-code-placement)
