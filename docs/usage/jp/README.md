# GoTorch 利用ガイド — 日本語

このドキュメントでは、GoTorch のコードベース全体（`src/` の 24 パッケージ、ルートファサード、`cmd/` の 5 つの実行可能ファイル）の使い方を説明します。各トピックに 1 ページを割り当てています。ステータスはファイルやインターフェースの存在ではなく、[`docs/TASK.md`](../../TASK.md) に基づいています。

## ステータス

- `Implemented（実装済み）`: 対応するタスクが `docs/TASK.md` で `[x]` になっており、ページ内の例が実際に利用可能な API を使用している。
- `部分実装`: API の一部は利用可能だが、残りは計画中。
- `計画中`: 実装はまだなく、例には **仮想コード / コンパイル不可** のラベルが付いている。
- `P0–P13 正規タスク外`: パッケージは存在して実装されているが、P0–P13 のタスク ID を持たない。

1.0 より前は API が変更される可能性があります。[P0 API レビュー](../../P0_API_REVIEW.md) を参照してください。

## ルートファサード

| トピック | ステータス | インポート |
| --- | --- | --- |
| [`gotorch`](root.md) | Implemented（実装済み） | `github.com/adhitiad/gotorch` |

## `src/` パッケージ

| トピック | ステータス | フェーズ |
| --- | --- | --- |
| [`autograd`](autograd.md) | Implemented（実装済み） | P2 |
| [`compiler`](compiler.md) | Implemented（実装済み） | P7 |
| [`compute`](compute.md) | Implemented（実装済み） | P3 |
| [`data`](data.md) | Implemented（実装済み） | P6 |
| [`device`](device.md) | Implemented（実装済み、P0–P13 正規タスク外） | — |
| [`distributed`](distributed.md) | Implemented（実装済み） | P0 + P10 |
| [`dtype`](dtype.md) | Implemented（実装済み） | P0 |
| [`errs`](errs.md) | Implemented（実装済み） | P0 |
| [`generation`](generation.md) | Implemented（実装済み） | P8 |
| [`inference`](inference.md) | Implemented（実装済み） | P8 |
| [`interop`](interop.md) | 部分実装 | P11 |
| [`memory`](memory.md) | Implemented（実装済み） | P4 |
| [`nn`](nn.md) | Implemented（実装済み） | P5 |
| [`optim`](optim.md) | Implemented（実装済み） | P5 |
| [`peft`](peft.md) | Implemented（実装済み） | P5 |
| [`platform`](platform.md) | Implemented（実装済み） | P0 |
| [`quantization`](quantization.md) | Implemented（実装済み） | P9 |
| [`runtime`](runtime.md) | Implemented（実装済み） | P0 |
| [`scheduler`](scheduler.md) | Implemented（実装済み） | P4 |
| [`shape`](shape.md) | Implemented（実装済み） | P0/P1 |
| [`storage`](storage.md) | Implemented（実装済み） | P0/P1 |
| [`tensor`](tensor.md) | Implemented（実装済み） | P1 |
| [`training`](training.md) | Implemented（実装済み） | P8 |
| [`transformer`](transformer.md) | Implemented（実装済み） | P5 |

## `cmd/` 実行可能ファイル

| トピック | ステータス | コマンド |
| --- | --- | --- |
| [`gotorch`](cmd-gotorch.md) | Implemented（実装済み） | `go run ./cmd/gotorch` |
| [`inference`](cmd-inference.md) | Implemented（実装済み） | `go run ./cmd/inference` |
| [`sft`](cmd-sft.md) | Implemented（実装済み） | `go run ./cmd/sft` |
| [`lora`](cmd-lora.md) | Implemented（実装済み） | `go run ./cmd/lora` |
| [`dpo`](cmd-dpo.md) | Implemented（実装済み） | `go run ./cmd/dpo` |

## その他の言語

- [Indonesia](../id/README.md)
- [English](../en/README.md)
- [日本語](README.md)（現在）
- [中文](../zh/README.md)

## 注記

このドキュメントは API を追加・変更しません。未完成モジュールの例には明確なラベルが付いており、既に有効な契約として扱ってはなりません。正規の契約は `docs/TASK.md`、`docs/CORE_CONTRACTS.md`、および各フェーズのドキュメントにあります。

GPU、TPU、NPU による実行は**まだサポートされていません**。`device.Deteksi()` は GPU 情報を受動的に報告するだけです。アクセラレーター対応は将来の計画であり、`docs/TASK.md` の P0–P13 タスクには含まれていません。
