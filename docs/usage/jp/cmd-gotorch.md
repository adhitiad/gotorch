# `cmd/gotorch` 実行可能ファイル

> ステータス: `Implemented（実装済み）` · パス: `cmd/gotorch/main.go` · フェーズ: P6（data engine）

## 概要

トークナイザを試し、`data` パッケージの概要を表示するための小さな CLI です。利用可能なコマンド: `version`、`tokenize`、`help`。

## 使い方

```bash
go run ./cmd/gotorch version
go run ./cmd/gotorch tokenize --tokenizer=byte --text="halo dunia"
go run ./cmd/gotorch tokenize --tokenizer=bpe --text="hello world" --vocab=200
go run ./cmd/gotorch tokenize --tokenizer=wordpiece --text="hello world" --vocab=200
go run ./cmd/gotorch tokenize --tokenizer=unigram --text="hello world" --vocab=200
go run ./cmd/gotorch help
```

## `tokenize` フラグ

- `--tokenizer`: `byte`（既定）、`bpe`、`wordpiece`、`unigram`。
- `--text`: 必須。エンコードした後に再デコードするテキスト。
- `--vocab`: テキストから学習するトークナイザの語彙サイズ。既定値は `200`。

このコマンドは、トークナイザ、元のテキスト、語彙サイズ、トークン数、ID、トークン、デコード結果を出力します。

## 契約

- BPE/WordPiece/Unigram トークナイザは `--text` 引数から学習されるため、同じ入力に対して結果は決定的です。
- `byte` は学習が不要で、256 バイトの語彙を使用します。
- 特定のテキストに対して `--vocab` が小さすぎる場合、要求された値より小さな語彙になることがあります。
- 引数エラーは終了コード `2`、エンコード/デコードエラーは終了コード `1` になります。

## 制限

- これはデモ用 CLI であり、本番用ではありません。JSON 出力、モデル用のサブコマンド、ファイルオプションはまだありません。
- ディスクからデータセットを読み込まず、`src/inference` も使用しません。
- 安定した CLI コマンド群を規定する P12 タスクはまだないため、このインターフェースは変更される可能性があります。

## 関連項目

- [`data` パッケージ](data.md)
- [ルートパッケージ](root.md)
- [P12 タスク一覧](../../TASK.md#p12--ecosystem--tooling)
