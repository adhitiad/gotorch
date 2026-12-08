# `cmd/gotorch` 可执行文件

> 状态：`Implemented（已实现）` · 路径：`cmd/gotorch/main.go` · 迭代：the data engine（数据引擎）

## 概述

用于 GoTorch 数据工具与运行时检查的 CLI。可用命令：`version`、`help`、`tokenize`、`env`、`model`、`validate`、`dispatch`、`registry`、`profile`。

## 用法

```bash
go run ./cmd/gotorch version
go run ./cmd/gotorch tokenize --tokenizer=byte --text="halo dunia"
go run ./cmd/gotorch tokenize --tokenizer=bpe --text="hello world" --vocab=200
go run ./cmd/gotorch tokenize --tokenizer=wordpiece --text="hello world" --vocab=200
go run ./cmd/gotorch tokenize --tokenizer=unigram --text="hello world" --vocab=200
go run ./cmd/gotorch env
go run ./cmd/gotorch dispatch --op=add --dtype=float32 --layout=contiguous
go run ./cmd/gotorch help
```

## `tokenize` 参数

- `--tokenizer`：`byte`（默认）、`bpe`、`wordpiece`、`unigram`。
- `--text`：必填；待编码后再解码回来的文本。
- `--vocab`：从文本训练得到的 tokenizer 的词表大小；默认 `200`。

该命令会打印 tokenizer、原始文本、词表大小、token 数量、ID、token 以及解码结果。

## `dispatch` 参数

- `--op`：必填；逗号分隔的操作名，最多 16 个不同名称。
- `--dtype`：GoTorch dtype 名称；默认 `float32`。
- `--layout`：`contiguous`（默认）或 `strided`。
- `--preference`：可选的后端类型 `reference`、`simd` 或 `blas`。

该命令报告已声明的后端 coverage，以及针对不支持的操作、dtype、layout 和后端生成的结构化 `problems` 代码。它不执行 kernel，也不分配张量 payload。

## 契约

- BPE/WordPiece/Unigram tokenizer 都是从 `--text` 参数训练得到的，因此相同输入的结果是确定性的。
- `byte` 无需训练，使用 256 字节的词表。
- 对某些文本而言 `--vocab` 过小，可能导致实际词表小于请求值。
- 参数错误返回退出码 `2`；编码/解码错误返回退出码 `1`。
- 所有命令都输出 CLI 契约中稳定的 JSON/文本 envelope。

## 限制

- 统一的 `convert`、`benchmark` 和 `serve` 命令尚未包含在此可执行文件中；serving 仍属于 `app/serving` 的应用组合边界。
- CLI 命令集仍在演进；新增命令遵循已发布的 CLI 契约。

## 参见

- [`data` 包](data.md)
- [根包](root.md)
- [开发者指南](../../README.md)
