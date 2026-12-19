# `cmd/gotorch-cabi` 可执行文件

> 状态：`Experimental` · 路径：`cmd/gotorch-cabi/main.go`

## 概述

GoTorch 可选的平面 C ABI 共享库构建目标（ADR-0024；v2 见 ADR-0025）。它是构建产物而非 CLI：构建后
为 FFI 消费者（C、C++、Python ctypes/cffi、C# P/Invoke、Rust）生成 `gotorch_cabi.dll`/`.so` 及生成的
C 头文件。所有逻辑都在纯 Go 的 `cabi` 包中；本命令是薄的 cgo `//export` shim，在每个边界提供 panic
抑制与对不可信 C 输入的有界转换。不带构建标签时它编译为 no-op 存根，因此 `go build ./...` 永远不需要
C 工具链。

## 用法

```bash
# 需要 CGo + C 工具链（gcc/clang/zig cc）；核心保持 zero-CGO。
go build -tags gotorch_cabi -buildmode=c-shared -o gotorch_cabi ./cmd/gotorch-cabi
# 稳定的消费者契约: src/cabi/gotorch.h（ABI 版本 20000）
# Linux 认证: cabi-export CI 任务（AMD64 + ARM64）
```

## 契约

- v2 界面：张量生命周期（f32/f64）、广播逐元素运算、rank-2 矩阵乘法、带按图编译缓存的图构建+执行、
  封闭的 `GT_OP_*` 操作码集合。
- 每个导出返回 `GT_OK`/负码，或失败时的 `0` 句柄；panic 变为 `GT_ERR_PANIC` 且绝不跨 ABI；C 输入在
  分配前进行边界验证。
- 不带标签时命令编译为 no-op 存根——默认构建图保持 zero-CGO。

## 限制

- 不能作为 CLI 运行（`main` 为 no-op）；它存在的意义是被链接。
- 仅 float32/float64；无图常量/属性；无取消。
- Linux 支持仅在 `cabi-export` CI 任务首次绿色运行之后才获认证（撰写时尚未认证）。

## 参见

- [`cabi` 包](cabi.md)
- [Polyglot 互操作指南](../../guides/POLYGLOT_INTEROPERABILITY.md)
- [ADR-0024](../../adr/0024-opt-in-flat-c-abi-export.md) · [ADR-0025](../../adr/0025-c-abi-v2-dtype-broadcast-graph.md)