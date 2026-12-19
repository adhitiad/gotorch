# cabi 包

> 状态：`Experimental` · Import: `github.com/adhitiad/gotorch/src/cabi` · 语言：中文

## 概述

GoTorch 可选的平面 C ABI FFI 导出（ADR-0024；v2 界面见 ADR-0025）的纯 Go 核心：面向张量、图与图值的
互斥锁保护不透明句柄表；错误码与最近错误存储；float32 与 float64 张量生命周期；Pure Go 参考后端上的
广播逐元素运算与 rank-2 矩阵乘法；以及带按图编译缓存的图构建/执行。包本身保持 zero-CGO——cgo shim
（`cmd/gotorch-cabi`，构建标签 `gotorch_cabi`）是独立的可选构建目标。

## 用法

```bash
go doc github.com/adhitiad/gotorch/src/cabi
go test ./src/cabi -count=1
# 共享库单独构建（需要 C 工具链）：
go build -tags gotorch_cabi -buildmode=c-shared -o gotorch_cabi ./cmd/gotorch-cabi
```

## 契约

- 句柄是不透明的 `uint64`；`0` 表示空/失败。每个非零句柄由调用方拥有，必须通过 `TensorFree` 恰好释放
  一次（张量与图）；图值句柄随图销毁并拒绝直接释放。二次释放/释放后使用返回 `GT_ERR_INVALID_HANDLE`
  而不会崩溃。
- 所有缓冲区数据都跨 ABI 边界复制（无别名、无共享内存）。图执行在同步调用期间借用输入张量，并在输出
  提取后在内部关闭中间生成张量。
- 错误码为 `GT_OK`/负 `GT_ERR_*`（含 `GT_ERR_DTYPE_MISMATCH`）；`SetLastError`/`RecordPanic`/
  `LastErrorSnapshot` 支撑 shim 的 panic 抑制——Go panic 绝不跨 ABI。
- 不可信 C 输入在分配前进行边界验证：元素数量（`MaxTensorElements` = 2^28）、形状秩
  （`MaxShapeRank` = 32）、图节点/值数量（`MaxGraphNodes`/`MaxGraphValues`）、图名长度
  （`MaxGraphNameBytes` = 1024）。
- 运算在 Pure Go 参考后端上执行：可移植、确定性、并发安全；v2 仅支持 float32/float64。
- 图执行按图句柄编译一次（缓存 plan + executor + registry）；任何变更都会使缓存失效；同一图的执行在
  内部串行化，不同图可并发执行。
- 默认构建图（`go build ./...`、`CGO_ENABLED=0`）原样包含此包——只有带标签的 shim 才需要 C 工具链。

## 限制

- 仅 v2 界面：无 float16/bfloat16/整数 dtype，无矩阵乘法广播，无图常量/节点属性，图编译为
  `MaxWorkers=1` 且无槽复用，无取消/超时，无 GPU 后端内核。

## 验证

```bash
go test ./src/cabi -count=1
CGO_ENABLED=0 go build ./...
```

## 参阅

- [Polyglot 互操作指南](../../guides/POLYGLOT_INTEROPERABILITY.md) · [`cmd/gotorch-cabi` 可执行文件](cmd-gotorch-cabi.md) · [`compute` 包](compute.md) · [`compiler` 包](compiler.md)