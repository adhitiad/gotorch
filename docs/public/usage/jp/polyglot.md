# polyglot パッケージ

> ステータス: `Experimental` · Import: `github.com/adhitiad/gotorch/src/polyglot` · 言語: 日本語

## 概要

外部 Python ツールと任意の Rust コンピュートアダプタ向けの、バージョン付き言語責任マトリクスと
フェイルクローズドなアダプタ交渉ポリシー。純粋な契約のみで、プロセス実行、トランスポート、
ペイロードプロトコルは含みません。

## 使用法

```bash
go doc github.com/adhitiad/gotorch/src/polyglot
go test ./src/polyglot -count=1
```

## 契約

- `Responsibilities()` は公開マトリクス（`ContractVersion = 1`）を返します。Go がテンソル意味論、
  モデル読込、推論、メモリ、スケジューリング、分散制御、オーケストレーションを所有します。
  Python は外部ツールとして最大で `optional` であり、ランタイム経路では `unsupported` です。
  Rust は限定されたコンピュート／ホストプロトコル役割でのみ `experimental` で、`required`
  になることは決してありません。
- 統合レベル（`required`、`optional`、`experimental`、`unsupported`）は依存関係を表し、
  成熟度ではありません。マトリクスは閉集合として検証されます。エリアの重複、トリムされて
  いない記述、Python/Rust の `required` ロール、Go の `unsupported` ロールは拒否されます。
- `Negotiate` は信頼できない `Advertisement` を信頼済み `HostRequirements` と照合します。
  不正な広告、`go` 言語、プロトコルバージョンの不一致、欠けた操作、許可されていない実験的操作は、
  閉じた理由コードを持つ非互換結果を返し、黙って受理されることは決してありません。
  不正なホスト要件はエラーです。
- どの結果にも明示的なフォールバック（`pure_go` または `fail_closed`）が付きます。
- `Discover` は上限付き `AdvertisementSource` を評価します。アダプタごとの独立した結果を
  アダプタ ID 順に並べ、重複は2回目以降を非互換とし、上限超過時は部分結果を返しません。
- このパッケージはリーフパッケージ（`src/errs` と標準ライブラリのみ）であり、インポートに
  Python、Rust、CGo、ネットワークサービスは一切不要です。

## 検証

```bash
go test ./src/polyglot -count=1
```

## 関連項目

- [ポリグロット相互運用ガイド](../../guides/POLYGLOT_INTEROPERABILITY.md) · [`interop` パッケージ](interop.md) · [`compute` パッケージ](compute.md)
