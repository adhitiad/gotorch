# `compute` 包

> 状态：`Implemented（已实现）` · 导入路径：`github.com/adhitiad/gotorch/src/compute` · 迭代：the compute layer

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
 DType: dtype.Float32,
 Layout: tensor.LayoutContiguous,
	}
	if err := spec.Validate(); err != nil {
 panic(err)
	}
	backend, err := registry.Select(spec, compute.Invocation{})
	if err != nil {
 fmt.Println("belum ada backend:", err)
 return
	}
	fmt.Println(backend.Name, backend.Kind)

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
- `Registry` 按确定性的优先级顺序选择第一个兼容后端（显式内核优先级，注册顺序打破平局）；`Close` 停止分发并关闭可选后端。
- 在支持 SIMD 的构建中通过 `GOEXPERIMENT=simd` 启用；AMD64 需要 AVX2，ARM64 需要 ASIMD。标量 fallback 必须存在。
- OpenBLAS 为 opt-in：需要 build tag `gotorch_blas` 以及 `GOTORCH_OPENBLAS_LIBRARY` 指向正确的库路径。
- `RemoteBackend`（`BackendRemoteProcess`）是 opt-in 后端，仅通过 `adapterproto` 协议将 float32/float64 二维 matmul 委托给进程隔离的 worker（例如 `tools/rust-adapter-worker/` 中的 Rust worker）。默认注册表从不隐式选择它；远程调用每次失败时都会执行已配置的回退（通常是 Pure Go 参考）。实测的端到端收益仅在较大尺寸上稳定存在（记录主机上 n=512 约 2 倍；n=256 边际，n=128 反而更慢）；详见多语言互操作指南。
- `ExecutionPolicy` 用 `min(BLASThreads, max(1, GOMAXPROCS/GoWorkers))` 限制 BLAS 线程数，不会修改进程的 `GOMAXPROCS`。

- Packed GGML 内核（`PackedDot`/`PackedMatVec`）逐行直接消费 packed 权重字节，不解码整个矩阵；不支持的类型会显式失败。

## 限制

- 支持的操作：add、sub、mul、div、neg、exp、log、relu、abs、sqrt、sigmoid、tanh、gt、lt、eq、max、min、sum、mean、sum_axes、mean_axes、matmul、concat、stack、split、where、gather、scatter。compute 中的 matmul 为 rank-2；`linalg.MatMul` 还支持批量广播。
- 二元运算支持广播。FP16/BF16 仅由 Pure Go 参考后端支持；SIMD、BLAS 和 autograd 仍为 float32/float64。可选的 LAPACK 适配器（`LAPACKDense`）提供 Solve、Cholesky 和 LeastSquares。复数运算没有 compute 路径。

## 参见

- [CPU Compute 策略](../../guides/CPU_COMPUTE.md)
- [`scheduler` 包](scheduler.md) · [`tensor` 包](tensor.md)
