# `cmd/gotorch` 実行可能ファイル

> ステータス: `Implemented（実装済み）` · パス: `cmd/gotorch/main.go`

## 概要

GoTorch のデータユーティリティとランタイム検査のための CLI です。コマンド: `version`、`help`、`tokenize`、`env`、`model`、`validate`、`dispatch`、`registry`、`profile`。

## 使い方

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

## `tokenize` フラグ

- `--tokenizer`: `byte`（既定）、`bpe`、`wordpiece`、`unigram`。
- `--text`: 必須。エンコードした後に再デコードするテキスト。
- `--vocab`: テキストから学習するトークナイザの語彙サイズ。既定値は `200`。

このコマンドは、トークナイザ、元のテキスト、語彙サイズ、トークン数、ID、トークン、デコード結果を出力します。

## `dispatch` フラグ

- `--op`: 必須。カンマ区切りの操作名で、最大 16 個の異なる名前。
- `--dtype`: GoTorch の dtype 名。既定値は `float32`。
- `--layout`: `contiguous`（既定）または `strided`。
- `--preference`: 任意。バックエンド種別 `reference`、`simd`、`blas`。

このコマンドは宣言されたバックエンド coverage と、未対応の操作・dtype・layout・バックエンドに対する構造化された `problems` コードを報告します。カーネルは実行せず、テンソル payload も割り当てません。

## 契約

- BPE/WordPiece/Unigram トークナイザは `--text` 引数から学習されるため、同じ入力に対して結果は決定的です。
- `byte` は学習が不要で、256 バイトの語彙を使用します。
- 特定のテキストに対して `--vocab` が小さすぎる場合、要求された値より小さな語彙になることがあります。
- 引数エラーは終了コード `2`、エンコード/デコードエラーは終了コード `1` になります。
- すべてのコマンドは CLI 契約の安定した JSON/テキスト envelope を出力します。

## 制限

- 統合された `convert`、`benchmark`、`serve` コマンドはまだこの実行可能ファイルに含まれていません。serving は `app/serving` のアプリ構成境界に残ります。
- CLI コマンド群はまだ発展中です。追加コマンドは公開された CLI 契約に従います。

## 関連項目

- [`data` パッケージ](data.md)
- [ルートパッケージ](root.md)
- [開発者向けガイド](../../README.md)
