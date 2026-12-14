# `cmd/gotorch-mcp` 実行ファイル

> ステータス: `Implemented（実装済み）` · パス: `cmd/gotorch-mcp/main.go`

## 概要

このリポジトリの GoTorch ドキュメントを MCP 対応エージェントに提供する、
読み取り専用の MCP（Model Context Protocol）サーバーです。パッケージごとに
インポートパスと利用可能なドキュメント言語の一覧、パッケージ/実行ファイルごとの
完全な利用ガイド、利用ガイド全体の部分文字列検索、そしてリポジトリの
`.agents/skills/` 配下のエージェントスキルを提供します。

同じドキュメントをオフライン/ローカルでもオンライン/リモートでも利用できるよう、
2 つのトランスポートで動作します。

- **stdio（既定）** — エージェントがこのプロセスをローカルで起動します。ネットワークは不要です。
- **HTTP** — リモートエージェント向けの JSON-RPC エンドポイント `POST /mcp`
  （および `/healthz`）。静的ベアラートークンで保護できます。インターネット向け利用では
  リバースプロキシで TLS を終端してください。

## 使い方

ローカル（オフライン）エージェント設定の汎用的な MCP クライアント形式：

```json
{
  "mcpServers": {
    "gotorch-docs": {
      "command": "go",
      "args": ["run", "./cmd/gotorch-mcp"]
    }
  }
}
```

フラグと環境変数：

```bash
go run ./cmd/gotorch-mcp                          # stdio、ドキュメントルート = cwd
go run ./cmd/gotorch-mcp -root /path/to/repo      # ドキュメントルートを明示
GOTORCH_DOCS_ROOT=/path/to/repo go run ./cmd/gotorch-mcp
go run ./cmd/gotorch-mcp -http 127.0.0.1:8080     # /mcp + /healthz で HTTP
GOTORCH_MCP_TOKEN=secret go run ./cmd/gotorch-mcp -http 127.0.0.1:8080
go run ./cmd/gotorch-mcp -version
```

フラグと環境変数：

```bash
go run ./cmd/gotorch-mcp                          # stdio、ドキュメントルート = cwd
go run ./cmd/gotorch-mcp -root /path/to/repo      # ドキュメントルートを明示
GOTORCH_DOCS_ROOT=/path/to/repo go run ./cmd/gotorch-mcp
go run ./cmd/gotorch-mcp -http 127.0.0.1:8080     # /mcp + /healthz で HTTP
go run ./cmd/gotorch-mcp -http 8080               # ポート値も 127.0.0.1 にバインド
GOTORCH_MCP_TOKEN=secret go run ./cmd/gotorch-mcp -http 127.0.0.1:8080
go run ./cmd/gotorch-mcp -http 127.0.0.1:8080 -allow-origin https://app.example.com
go run ./cmd/gotorch-mcp -version
```

ポート値のみの `-http` はループバックにバインドされます。その他のアドレス（`:8080`、`0.0.0.0:8080`、ホスト名、LAN IP）はリモートと見なされ、空でない `GOTORCH_MCP_TOKEN`/`-token` が必要であり、TLS 警告が記録されます。リモートクライアントは `Authorization: Bearer <token>` を送信します。

### HTTP プロトコルの動作

エンドポイントはステートレスな per-request `_meta` を伴う MCP `2026-07-28` と、フリーズされたレガシー `2025-03-26` initialize パスを話します。セッション、`Mcp-Session-Id`、スタンドアロンの GET ストリーム、SSE レスポンスはありません。

- モダンリクエストは `MCP-Protocol-Version: 2026-07-28`、`Mcp-Method`、`Mcp-Name`（`tools/call` の場合）を送信する必要があります。ヘッダーはボディと比較され、不一致は `400` + `-32020` です。`_meta` の欠如は `400` + `-32602`、サポートされていないバージョンは `400` + `-32022`（サポートバージョン一覧付き）です。
- レガシー `initialize` クライアントはヘッダーを省略できます。`MCP-Protocol-Version` の欠如は、ボディにモダン `_meta` を持たない場合のみ、pre-`2025-06-18` トラフィックとして扱われます。
- `Content-Type: application/json` が必要であり、`Accept` は JSON を許容する必要があります。SSE 専用クライアントは `406` で拒否されます。サーバーは常に単一の JSON オブジェクトを返すためです。
- `Origin` は認証の前に検証されます。存在する `Origin` 値はループバックか `-allow-origin` で登録されている必要があります。`null`、`file://`、パスを含む、未知のオリジンは `403` です。`Origin` の欠如は、ブラウザは常に送信するためブラウザの安全性を緩和するものではない非ブラウザクライアント（CLI エージェントなど）に対して許容されます。
- 通知は空ボディの `202` で受け入れられます。GET/DELETE/PUT/PATCH は `Allow: POST` の `405` を返します。1 MiB を超えるボディは `413`、16 MiB を超えるレスポンスは拒否、リクエストタイムアウトは 30 秒、過剰な同時接続は `Retry-After` を伴う `503` です。

## リソース

サーバーは承認済みの使用文書に対する読み取り専用 MCP リソースを `docs/public/usage/{en,id,jp,zh}` からライブ検出で公開します：

| リソース URI パターン | 用途 |
| --- | --- |
| `gotorch-docs://docs/public/usage/{lang}/{name}.md` | 使用文書 1 ページの完全な Markdown（`text/markdown`） |

- `resources/list` は URI、名前、MIME タイプ、サイズを備えたすべての利用可能なリソースを返します。
- `resources/read` は URI による 1 つのリソースのテキストコンテンツを返します。
- URI 解決は承認済みの公開文書ルートに制限され、パストラバーサル、シンボリックリンクエスケープ、サポートされないスキーム（`file://`、`http://` など）は拒否されます。
- 各リソースファイルは 1 MiB に制限され、UTF-8 として検証されます。

## ツール

| ツール | 用途 |
| --- | --- |
| `list_packages` | ドキュメント化された全パッケージ/実行ファイル：名前、インポートパス、言語、ドキュメントパス、ステータス、ソースの存在 |
| `get_package_docs` | 1 ページ分の完全な Markdown（`name`、任意で `language`: en/id/jp/zh） |
| `search_docs` | 部分文字列の大文字小文字を区別しない検索（`query`、任意で `language`/`limit`）。行番号とスニペット付き |
| `list_skills` | リポジトリのスキル（名前、説明、パス） |
| `get_skill` | スキルディレクトリ名による `SKILL.md` の完全な内容 |

## 契約

- ライブ追随：パッケージ、実行ファイル、スキルの取得はツール呼び出しごとに
  ドキュメントツリーとソース配置を読み直します（キャッシュなし）。そのため、
  framework の更新（パッケージ/ページ/スキルの追加・削除・変更）はサーバーの
  再起動なしに即時に反映されます。使用ガイドの無いソースディレクトリも、
  言語なしの未ドキュメントとして表示されます。
- 読み取り専用です。サーバーがファイルに書き込んだり、コードを実行したり、
  外向きネットワークリクエストを行ったりすることはありません。開くソケットは
  `-http` モードの HTTP リスナーのみです。
- ドキュメントルートには `docs/public/usage/en/` が含まれている必要があります。
  含まれていない場合、起動は明確なエラーで即座に失敗します。`.agents/skills/` が
  無い場合は空のスキル一覧が返るだけです。
- パッケージ名はパストラバーサルに対して検証されます。未知のパッケージ/言語/スキルは
  ツールエラー（`isError: true`）として返されます。
- 通知には応答しません。未知のメソッド/ツールは MCP の慣例に従います。

## 制限

- HTTP トランスポートは意図的に最小です。POST ごとに単一の JSON リクエスト/レスポンスで、サーバー主導の SSE ストリーム、セッション、再開はありません。
- 静的ベアラートークンは 1 つだけです。クライアントごとの識別や細かな認可はありません。共有デプロイでは信頼できるリバースプロキシで TLS 終端とクライアント認証を配置してください。転送ヘッダーは信頼されません。
- `list_packages` の `SourceExists` はリポジトリ全体のチェックアウト配置を反映します。ドキュメントのみのデプロイでは、ドキュメントは提供されても false になる場合があります。

## 関連項目

- [ルートパッケージ](root.md)
- [`workflow` パッケージ](workflow.md)
- [利用ガイド索引](README.md)
