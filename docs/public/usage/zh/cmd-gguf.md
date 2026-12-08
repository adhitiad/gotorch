# `cmd/gguf` 可执行文件

> 状态：`Implemented（已实现）` · 路径：`cmd/gguf/main.go`

## 概述

面向 Go 原生 GGUF 运行时（TASK_14）的离线 CLI：检查与验证 GGUF 文件、
加载 GGUF 模型并报告其描述符、从提示词生成文本、基准测试加载+前向、
打印已签收的量化兼容性清单，并针对默认 CPU 注册表协商 ONNX 算子能力。
全部在纯 GoTorch 中运行；不涉及 Python、CGo 或外部 ONNX 运行时。

## 用法

```bash
go run ./cmd/gguf help
go run ./cmd/gguf inspect --path=model.gguf
go run ./cmd/gguf validate --path=model.gguf
go run ./cmd/gguf load --path=model.gguf --dtype=F32
go run ./cmd/gguf generate --path=model.gguf --prompt="hello" --max-new=16
go run ./cmd/gguf benchmark --path=model.gguf --runs=5
go run ./cmd/gguf manifest
go run ./cmd/gguf capabilities --path=model.onnx
```

| 命令 | 必需标志 | 用途 |
| --- | --- | --- |
| `inspect` | `--path` | 打印版本、对齐、元数据和张量列表 |
| `validate` | `--path` | 解析文件并验证张量可读 |
| `load` | `--path`，可选 `--dtype`（默认 `F32`） | 加载模型并打印描述符/清单摘要 |
| `generate` | `--path`、`--prompt`，可选 `--max-new` | 生成文本；优先使用 GGUF 元数据绑定的分词器，否则回退到小型演示分词器 |
| `benchmark` | `--path`，可选 `--runs`（默认 5） | 对固定虚拟输入计时加载+重复前向，含堆/载荷指标 |
| `manifest` | 可选 `--platform`（`GOOS/GOARCH`） | 以 JSON 打印量化兼容性清单 |
| `capabilities` | `--path`（ONNX 文件） | 针对默认 CPU 注册表协商 ONNX 算子（JSON） |

## 契约

- 参数错误（缺少标志、未知命令）以代码 `2` 退出；解析/加载/生成失败以代码 `1`
  退出；成功为 `0`。
- `generate` 将总 token 数限制在 128 或模型最大位置中的较小者，确保生成不超出
  模型上下文。
- `benchmark` 使用固定虚拟输入 `[0 1 2 3]`；其 tokens/sec 与堆数值用于比较，
  不是质量主张。

## 限制

- 仅支持的推理子集中包含的 GGUF 架构能被加载；子集之外的架构或张量类型在加载时
  会显式失败。
- 若无 GGUF 绑定分词器，`generate` 使用小型演示 BPE 词表（pad/bos/eos + `a`、`b`、`c`）
  以便演示提示词；真实文本质量需要模型绑定分词器。
- `capabilities` 报告封闭的 CPU 算子注册表子集；没有完全可用的推荐后端时会报告到
  stderr，不会隐藏。

## 参见

- [`inference` 包](inference.md)
- [`interop` 包](interop.md)
- [开发者工具](../../README.md)
