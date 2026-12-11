# `gpu` 包

> 状态：`Experimental（实验性）` · 导入路径：`github.com/adhitiad/gotorch/src/gpu`

## 概述

`gpu` 包提供可选项的 GPU 后端引用路径：显式设备发现、显式设备选择，以及有界的 host-to-device 与 device-to-host 张量传输。它不探测硬件、加载供应商运行时、分配设备内存，或执行内核。

## 用法

```go
package main

import (
	"context"

	"github.com/adhitiad/gotorch/src/accelerator"
	"github.com/adhitiad/gotorch/src/gpu"
	"github.com/adhitiad/gotorch/src/tensor"
)

func main() {
	config := gpu.DefaultConfig()
	config.Enabled = true
	config.Device = accelerator.Device{Kind: accelerator.DeviceKindGPU, ID: "cuda:0"}

	discovery, err := gpu.Discover(context.Background(), config)
	if err != nil {
		panic(err)
	}
	_ = discovery

	source, err := tensor.From([]float32{1, 2, 3, 4}, 2, 2)
	if err != nil {
		panic(err)
	}
	defer source.Close()

	transferer, err := gpu.NewTransferer(context.Background(), config)
	if err != nil {
		panic(err)
	}

	buffer, receipt, err := transferer.ToDevice(context.Background(), source)
	if err != nil {
		panic(err)
	}
	defer buffer.Close()
	host, _, err := transferer.ToHost(context.Background(), buffer)
	if err != nil {
		panic(err)
	}
	defer host.Close()
	_ = receipt
}
```

## 契约

- 发现需要 `gotorch_gpu` 构建标签和已启用的配置。
- 选择是显式的，不会回退到其他设备。
- 传输受资源上限、超时和显式回退策略约束。

## 限制

- 该包尚未执行 GPU 内核，不声明能力支持，也不提供一致性证据。
- 混合精度与容差策略通过 `gpu.PrecisionPolicy` 声明；未声明的计算 dtype 会显式失败。

## 参见

- [`accelerator` 包](accelerator.md)
- [GPU 后端指南](../../guides/GPU_BACKEND.md)
