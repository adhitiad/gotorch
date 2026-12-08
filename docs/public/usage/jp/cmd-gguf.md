# `cmd/gguf` 実行ファイル

> ステータス: `Implemented（実装済み）` · パス: `cmd/gguf/main.go`

## 概要

Go ネイティブ GGUF ランタイム（TASK_14）のオフライン CLI です。GGUF ファイルの
検査と検証、GGUF モデルのロードとそのディスクリプタの報告、プロンプトからの
テキスト生成、ロード+フォワードのベンチマーク、署名済み量子化互換性マニフェストの
出力、デフォルト CPU レジストリに対する ONNX 演算子のケイパビリティ交渉を行います。
すべて純粋な GoTorch で動作し、Python、CGo、外部 ONNX ランタイムは関与しません。

## 使い方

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

| コマンド | 必須フラグ | 用途 |
| --- | --- | --- |
| `inspect` | `--path` | バージョン、アライメント、メタデータ、テンソル一覧を表示 |
| `validate` | `--path` | ファイルを解析し、テンソルが読み取り可能か検証 |
| `load` | `--path`、任意で `--dtype`（既定 `F32`） | モデルをロードし、ディスクリプタ/マニフェスト概要を表示 |
| `generate` | `--path`、`--prompt`、任意で `--max-new` | テキストを生成。GGUF メタデータからバインドされたトークナイザを優先し、小さなデモ用トークナイザにフォールバック |
| `benchmark` | `--path`、任意で `--runs`（既定 5） | 固定のダミー入力でロード+フォワードを繰り返し計測（ヒープ/ペイロード指標付き） |
| `manifest` | 任意で `--platform`（`GOOS/GOARCH`） | 量子化互換性マニフェストを JSON で表示 |
| `capabilities` | `--path`（ONNX ファイル） | デフォルト CPU レジストリに対して ONNX 演算子を交渉（JSON） |

## 契約

- 引数エラー（フラグ不足、未知のコマンド）はコード `2` で終了します。
  解析/ロード/生成の失敗はコード `1`、成功は `0` です。
- `generate` は総トークンを 128 またはモデルの最大位置のうち小さい方に制限するため、
  生成がモデルのコンテキストを超えることはありません。
- `benchmark` は固定のダミー入力 `[0 1 2 3]` を使用します。tokens/sec とヒープの数値は
  比較用であり、品質の主張ではありません。

## 制限

- ロードできるのはサポート対象の推論サブセットにある GGUF アーキテクチャのみです。
  サブセット外のアーキテクチャやテンソル型はロード時に明示的に失敗します。
- GGUF にバインドされたトークナイザが無い場合、`generate` はプロンプトを
  デモンストレーションできるよう小さいデモ用 BPE 語彙（pad/bos/eos + `a`、`b`、`c`）を
  使います。実際のテキスト品質にはモデルにバインドされたトークナイザが必要です。
- `capabilities` は閉じた CPU 演算子レジストリのサブセットを報告します。
  推奨バックエンドが無い場合は隠さず stderr に報告されます。

## 関連項目

- [`inference` パッケージ](inference.md)
- [`interop` パッケージ](interop.md)
- [開発ツール](../../README.md)
