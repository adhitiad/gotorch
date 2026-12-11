# `machine` 包

> 状态：`Implemented（已实现）` · 导入路径：`github.com/adhitiad/gotorch/src/machine`

## 概述

`machine` 包实现强制的计算机器门禁。它拒绝不受支持的目标、不可信的 CPU 特性快照，以及缺失的纯 Go 参考后端。

## 用法

```go
package main

import (
	"github.com/adhitiad/gotorch/src/machine"
)

func main() {
	if err := machine.Check(); err != nil {
		panic(err)
	}
}
```

## 契约

- `machine.Inspect` 返回机器快照而不执行门禁。
- `machine.Check` 执行门禁，并将失败包装为已记录的哨兵错误。

## 限制

- 门禁本身不探测加速器硬件；加速器特定检查位于各自的包中。

## 参见

- [`gpu` 包](gpu.md)
- [GPU 后端指南](../../guides/GPU_BACKEND.md)
