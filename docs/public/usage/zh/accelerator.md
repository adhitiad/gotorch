# `accelerator` 包

> 状态：`Experimental（实验性）` · 导入路径：`github.com/adhitiad/gotorch/src/accelerator`

## 概述

`accelerator` 包定义加速器契约：设备、能力、后端、覆盖、布局、资源、选择和传输 receipt。可选项的 GPU 后端使用这个边界。

## 用法

```go
package main

import (
	"context"

	"github.com/adhitiad/gotorch/src/accelerator"
	"github.com/adhitiad/gotorch/src/gpu"
)

func main() {
	config := gpu.DefaultConfig()
	config.Enabled = true
	config.Device = accelerator.Device{Kind: accelerator.DeviceKindGPU, ID: "cuda:0"}
	config.Capabilities = accelerator.Capabilities(accelerator.CapabilityFP16)

	discovery, err := gpu.Discover(context.Background(), config)
	if err != nil {
		panic(err)
	}
	_ = discovery
}
```

## 契约

- 设备标识符、能力需求和后端注册是显式的。
- 传输请求和 receipt 在执行前经过校验。
- 覆盖条目区分未支持、引用、实验和一致性验证状态。

## 限制

- 该包只定义契约和元数据；具体执行需要加速器实现。

## 参见

- [`gpu` 包](gpu.md)
- [GPU 后端指南](../../guides/GPU_BACKEND.md)
