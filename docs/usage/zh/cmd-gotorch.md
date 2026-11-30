# `cmd/gotorch` 可执行文件

> 状态：`Implemented（已实现）` · 路径：`cmd/gotorch/main.go` · 阶段：P6（数据引擎）

## 概述

用于试用 tokenizer 并查看 `data` 包摘要的小型 CLI。可用命令：`version`、`tokenize`、`help`。

## 用法

```bash
go run ./cmd/gotorch version
go run ./cmd/gotorch tokenize --tokenizer=byte --text="halo dunia"
go run ./cmd/gotorch tokenize --tokenizer=bpe --text="hello world" --vocab=200
go run ./cmd/gotorch tokenize --tokenizer=wordpiece --text="hello world" --vocab=200
go run ./cmd/gotorch tokenize --tokenizer=unigram --text="hello world" --vocab=200
go run ./cmd/gotorch help
```

## `tokenize` 参数

- `--tokenizer`：`byte`（默认）、`bpe`、`wordpiece`、`unigram`。
- `--text`：必填；待编码后再解码回来的文本。
- `--vocab`：从文本训练得到的 tokenizer 的词表大小；默认 `200`。

该命令会打印 tokenizer、原始文本、词表大小、token 数量、ID、token 以及解码结果。

## 契约

- BPE/WordPiece/Unigram tokenizer 都是从 `--text` 参数训练得到的，因此相同输入的结果是确定性的。
- `byte` 无需训练，使用 256 字节的词表。
- 对某些文本而言 `--vocab` 过小，可能导致实际词表小于请求值。
- 参数错误返回退出码 `2`；编码/解码错误返回退出码 `1`。

## 限制

- 这是演示用 CLI，不是生产 CLI；尚无 JSON 输出、模型子命令或文件选项。
- 不从磁盘加载数据集，也不使用 `src/inference`。
- 目前还没有 P12 任务规定稳定的 CLI 命令组；该接口可能变化。

## 参见

- [`data` 包](data.md)
- [根包](root.md)
- [P12 任务列表](../../TASK.md#p12--ecosystem--tooling)
