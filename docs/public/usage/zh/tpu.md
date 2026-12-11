# `tpu` 包

> 状态：`Experimental（实验性）` · 导入路径：`github.com/adhitiad/gotorch/src/tpu`

## 概述

`tpu` 包提供可选项的 TPU 适配器原型：加速器适配器注册表的参考 `AdapterProvider`。它声明 TPU 设备能力（FP16、BF16、Int8、MatrixMultiply、SparseMatMul、EmbeddingLookup、DynamicShapes），并为 `tpu:0` 和 `tpu:1` 返回静态参考描述符，而不探测硬件或加载供应商 SDK。

## 用法

```go
package main

import (
	"context"

	"github.com/adhitiad/gotorch/src/accelerator"
	"github.com/adhitiad/gotorch/src/tpu"
	"github.com/adhitiad/gotorch/src/platform"
)

func main() {
	// 显式注册 TPU 适配器
	registry := &accelerator.AdapterRegistry{}
	if err := registry.Register(tpu.TPURegistration()); err != nil {
		panic(err)
	}

	// 使用可选构建标签发现 TPU 设备
	opts := accelerator.AdapterDiscoveryOptions{
		Runtime:               platform.Current(),
		AllowedAdapterBuildTags: []accelerator.AdapterBuildTag{accelerator.AdapterBuildTag("gotorch_tpu")},
	}
	result, err := registry.Discover(context.Background(), opts)
	if err != nil {
		panic(err)
	}
	_ = result
}
```

## 契约

- 需要 `gotorch_tpu` 构建标签；没有它 `NewTPUAdapter()` 返回 `nil`。
- `Discover` 从不因缺少 SDK 而失败——返回空切片。
- 设备描述符声明能力：FP16、BF16、Int8、MatrixMultiply、SparseMatMul、EmbeddingLookup、DynamicShapes。
- 参考运行时/驱动版本：`tpu-v2` / `ref-1.0`。

## 限制

- 该包不执行 TPU 内核、不探测硬件、不加载供应商运行时。
- 它是用于测试适配器契约集成的参考原型。
- 此原型中未声明混合精度和量化 dtype（Int4）。

## 参见

- [`accelerator` 包](../accelerator.md)
- [TPU 适配器指南](../../guides/TPU_ADAPTER.md)