# `platform` 包

> 状态：`Implemented（已实现）` · 导入路径：`github.com/adhitiad/gotorch/src/platform` · 阶段：P0

## 概述

`platform.Target` 将 OS/架构组合映射到 `SupportLevel`。本包用于静态兼容性判断，不用于运行时 SIMD 能力检测。

## 用法

```go
package main

import (
	"fmt"

	"github.com/adhitiad/gotorch/src/platform"
)

func main() {
	target := platform.Current()
	fmt.Println(target.OS, target.Arch, target.SupportLevel(), target.Supported())

	custom := platform.Target{OS: "linux", Arch: "arm64"}
	fmt.Println(custom.Supported(), custom.SupportLevel())
}
```

## 契约

- 主要平台：Windows AMD64。兼容平台：Linux AMD64 和 Linux ARM64。
- `SupportLevel` 描述 CI 验证承诺，并不保证所有目标平台上所有功能都可用。
- 对验证矩阵中的目标，`Supported()` 返回 true。
- 运行时 CPU 特性检测位于 `compute.DetectCPUFeatures()`。

## 限制

- 核心平台契约中不含 GPU/CUDA/DirectML/CGo 支持。GPU、TPU 和 NPU 均不是执行后端；`src/device` 仅被动报告 GPU 信息。加速器计划在 [`docs/TASK.md`](../../TASK.md) 中尚未列为 P0–P13 任务。
- `Current()` 读取 `runtime.GOOS`/`runtime.GOARCH`；不检查 OS 版本或微架构。

## 参见

- [平台矩阵](../../PLATFORMS.md)
- [`compute` 包](compute.md)
