# `cmd/gateway` 実行ファイル

> Status: `Implemented` · Path: `cmd/gateway/main.go`

## 概要

1 つのローカル GGUF モデル向けに、バージョン付き HTTP 推論 API サブセット（TASK_17 の T17.1）を配信します：`cmd/gguf` と同じ `inference` ローダでモデルを読み込み、`gateway.GGUFBackend` で包み、`/v1/chat/completions`（SSE ストリーミング付き）、`/v1/models`、ヘルス、レディネス、制限付き診断を配信します。すべて純粋な GoTorch で、Python、ホステッドサービス、HTTP リスナー自体以外のネットワーク依存はありません。リモートワーカーへの routing と TLS 終端はこの実行ファイルには含まれません。

## 使い方

```bash
go run ./cmd/gateway -path=model.gguf -addr=127.0.0.1:8080
curl -s localhost:8080/v1/models
curl -s localhost:8080/v1/chat/completions -H 'Content-Type: application/json' \
  -d '{"messages":[{"role":"user","content":"hi"}],"max_tokens":16}'
curl -sN localhost:8080/v1/chat/completions -H 'Content-Type: application/json' \
  -d '{"messages":[{"role":"user","content":"hi"}],"stream":true}'
```

| Flag | Default | Purpose |
| --- | --- | --- |
| `-addr` | `127.0.0.1:8080` | リッスンアドレス（デフォルトはループバック） |
| `-path` | 必須 | GGUF モデルファイル |
| `-model` | ファイルベース名 | 登録モデル ID |
| `-max-new` | `128` | 構築時に固定される生成器の新規トークン上限 |
| `-max-prompt-tokens` | `512` | 生成器のプロンプトトークン上限 |
| `-auth-token-env` | `GOTORCH_GATEWAY_TOKEN` | 任意のベアラートークンを保持する環境変数 |
| `-worker` | false | 推論APIの代わりにワーカーHTTPプロトコル（`/worker/chat`、stream、embed）を配信 |
| `-tls-cert` / `-tls-key` | 空 | TLSサーバー証明書/鍵ファイル（両方必須） |
| `-client-ca` | 空 | 検証済みクライアント証明書を必須とするCAファイル（mTLS） |
| `-allow-plaintext` | false | 非ループバックアドレスでの平文HTTPを明示的に許可 |

## 契約

- フラグエラーは終了コード `2`、モデル読み込みと配信の失敗は終了コード `1`、通常シャットダウン（SIGINT/SIGTERM）は終了コード `0` で終了します。
- モデルは GGUF メタデータに結び付けられたトークナイザーを必須とし、この配信経路にデモトークナイザーのフォールバックはありません。
- ベアラートークンは環境変数から読み込まれ、argv から読まれることは決してなく、出力されることもありません。トークンがない場合、`/healthz` 以外のエンドポイントは同一マシン上のローカルプロセスに開かれています（デフォルトのループバック）。
- プロンプトと出力の内容は記録されず、起動行にはアドレス、モデル ID、認証状態のみが出力されます。

## 制限

- 埋め込み GGUF モデルは 1 つのみです。埋め込みアプリケーションが `gateway` パッケージ経由で埋め込みバックエンドを登録するまで、embeddings エンドポイントはモデル未対応と報告します。
- リクエストごとの `max_tokens` はゲートウェイの上限で制限されますが、有効な生成上限は構築時の `-max-new` で固定されます。
- この実行ファイルに TLS リスナー、ワーカー登録、マルチモデル routing は含まれません（後続の TASK_17 サブタスクが担当します）。

## 関連項目

- [`gateway` パッケージ](gateway.md)
- [`inference` パッケージ](inference.md)
- [`cmd-gguf` 実行ファイル](cmd-gguf.md)
