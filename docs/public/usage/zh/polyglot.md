# polyglot 包

> 状态：`Experimental` · Import: `github.com/adhitiad/gotorch/src/polyglot` · 语言：中文

## 概述

面向外部 Python 工具与可选 Rust 计算适配器的版本化语言责任矩阵与失效关闭式适配器协商策略。
仅包含纯契约：不执行进程、不提供传输、不定义载荷协议。

## 用法

```bash
go doc github.com/adhitiad/gotorch/src/polyglot
go test ./src/polyglot -count=1
```

## 契约

- `Responsibilities()` 返回已发布的矩阵（`ContractVersion = 1`）：Go 拥有张量语义、模型加载、
  推理、内存、调度、分布式控制与编排；Python 作为外部工具至多为 `optional`，在运行时路径上为
  `unsupported`；Rust 仅在受限的计算/主机协议角色中为 `experimental`，且永不为 `required`。
- 集成级别（`required`、`optional`、`experimental`、`unsupported`）表示依赖关系，而非成熟度。
  矩阵按闭集校验：区域重复、未修剪的描述、Python/Rust 的 `required` 角色或 Go 的
  `unsupported` 角色都会被拒绝。
- `Negotiate` 将不受信任的 `Advertisement` 与受信任的 `HostRequirements` 进行比较。无效的
  广告、`go` 语言、协议版本不匹配、缺失的操作以及不允许的实验性操作都会返回带闭集理由代码的
  不兼容结果，绝不会被静默接受。无效的主机需求则返回错误。
- 每个结果都带有显式回退策略（`pure_go` 或 `fail_closed`）。
- `Discover` 评估有上限的 `AdvertisementSource`：各适配器独立判定、按适配器 ID 排序、重复项在
  首次出现之后判定为不兼容，且源超限时不返回部分结果。
- 本包是叶包（仅依赖 `src/errs` 与标准库），因此导入它从不需要 Python、Rust、CGo 或网络服务。

## 验证

```bash
go test ./src/polyglot -count=1
```

## 参阅

- [多语言互操作指南](../../guides/POLYGLOT_INTEROPERABILITY.md) · [`interop` 包](interop.md) · [`compute` 包](compute.md)
