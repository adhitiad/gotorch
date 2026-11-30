# `compute` 包

> 状态：`Implemented（已实现）` · 导入路径：`github.com/adhitiad/gotorch/src/compute` · 阶段：P3

## 概述

`compute` 定义 kernel 契约和后端注册表。Pure Go 参考路径始终可用；SIMD 和 OpenBLAS 是根据 `KernelSpec` 与 `Invocation` 选择的可选路径。

## 用法

```go
package main

import (
	"fmt"

	"github.com/adhitiad/gotorch/src/compute"
	"github.com/adhitiad/gotorch/src/dtype"
	"github.com/adhitiad/gotorch/src/tensor"
)

func main() {
	registry, err := compute.NewDefaultCPURegistry()
	if err != nil {
		panic(err)
	}
	defer registry.Close()

	fmt.Println(registry.Backends()) // urutan pilihan yang deterministik

	spec := compute.KernelSpec{
		Operation: compute.OpAdd,
		DType:     dtype.Float32,
		Layout:    tensor.LayoutContiguous,
	}
	if err := spec.Validate(); err != nil {
		panic(err)
	}
	backend, err := registry.Select(spec, compute.Invocation{})
	if err != nil {
		fmt.Println("belum ada backend:", err)
		return
	}
	fmt.Println(backend.Name(), backend.Kind())

	tolerance, ok := compute.DefaultTolerance(compute.OpAdd, dtype.Float32)
	fmt.Println(tolerance.Close(1.0000001, 1.0), ok)

	policy := compute.DefaultExecutionPolicy()
	fmt.Println(policy.EffectiveBLASThreads(), policy.Validate())
	fmt.Println(compute.DetectCPUFeatures())
}
```

## 契约

- `Run` 和 `Registry.Execute` 接受 `context.Context`，并在安全边界处响应取消。
- `Invocation` 借用 `Argument`（元数据 + 存储 + 偏移量）；`Execute` 返回后后端不得继续持有它。
- `Registry` 按确定性的注册顺序选择第一个兼容后端；`Close()` 停止分发并关闭可选后端。
- 在支持 SIMD 的构建中通过 `GOEXPERIMENT=simd` 启用；AMD64 需要 AVX2，ARM64 需要 ASIMD。标量 fallback 必须存在。
- OpenBLAS 为 opt-in：需要 build tag `gotorch_blas` 以及 `GOTORCH_OPENBLAS_LIBRARY` 指向正确的库路径。
- `ExecutionPolicy` 用 `min(BLASThreads, max(1, GOMAXPROCS/GoWorkers))` 限制 BLAS 线程数，不会修改进程的 `GOMAXPROCS`。

## 限制

- 支持的操作：add、sub、mul、div、neg、exp、log、relu、sum、mean、matmul。BLAS 路径的 matmul 仅支持 rank-2 contiguous 的 float32/float64。
- 尚不支持广播、batched matmul、LAPACK solve/分解，或低精度/复数算术。

## 参见

- [CPU Compute 策略](../../CPU_COMPUTE.md)
- [`scheduler` 包](scheduler.md) · [`tensor` 包](tensor.md)
