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
- ドキュメント面は静的ベアラートークンを 1 つだけ使います。ランタイムツール（以下）はさらに、役割を持つ検証済みクライアント単位のプリンシパルを要求します。トランスポートトークンだけではランタイムアクセスは得られません。共有デプロイでは信頼できるリバースプロキシで TLS 終端してください。転送ヘッダーは、ランタイム識別用に明示的に設定した場合のみ信頼されます（ランタイムツールを参照）。
- `list_packages` の `SourceExists` はリポジトリ全体のチェックアウト配置を反映します。ドキュメントのみのデプロイでは、ドキュメントは提供されても false になる場合があります。

## ランタイムツール（オプション、デフォルト無効）

同じ実行ファイルは、オプションで小さな境界付きランタイム面を提供できます。**デフォルトでは無効**です。`-runtime-config` がなければ、サーバーは上で述べたとおりドキュメント専用です。shell、サブプロセス、コード実行、ファイル書き込み、外部ネットワーク、モデルダウンロード、学習、チェックポイント書き込み、デプロイ、ワーカー制御のツールはありません。

| ツール | 目的 |
| --- | --- |
| `runtime_status` | 境界付きの ready/degraded/unavailable 要約とモデル/バックエンド数（推論の可用性は決して報告しません） |
| `list_approved_models` | オペレータ許可リストのエイリアスとイミュータブルな revision、安定順、パスなし |
| `inspect_approved_model` | 許可リストの 1 エイリアス: アーキテクチャ、dtype、形式、量子化、トークナイザ、revision、証拠レベル、フォールバック理由 |
| `list_available_backends` | 登録済みアーティファクトアダプタとそのステータス/証拠。登録自体が実行可能サポートとして報告されることはありません |
| `run_bounded_inference` | 事前ロード済み許可モデルに対する同期の境界付き生成 1 回。モデルが実際にロードされた場合のみ広告されます |

非同期結果ツールはありません。呼び出しは同期かつ境界付きで、拒否された未知エイリアスには、保護されたエイリアスの存在を漏らさない単一の汎用的拒否が返ります。

### 有効化とプロビジョニング

```bash
go run ./cmd/gotorch-mcp -http 127.0.0.1:8080 \
  -runtime-config /path/to/runtime-tools.json \
  -runtime-registry /path/to/models.json
```

無効または不完全な設定は起動をフェイルクローズで失敗させます。設定例（期間は `"30s"` のような文字列可。このファイルに秘密情報を置かないでください）:

```json
{
  "enabled": true,
  "model_aliases": [
    { "alias": "qwen-05b", "model_name": "qwen2.5-0.5b-instruct", "revision": "9217f5db79a29953eb74d5343926648285ec7e67" }
  ],
  "tool_policies": [
    { "name": "runtime_status", "enabled": true, "authorized_roles": ["operator"] },
    { "name": "list_approved_models", "enabled": true, "authorized_roles": ["operator"] },
    { "name": "inspect_approved_model", "enabled": true, "authorized_roles": ["operator"] },
    { "name": "list_available_backends", "enabled": true, "authorized_roles": ["operator"] },
    { "name": "run_bounded_inference", "enabled": true, "authorized_roles": ["operator"],
      "max_input_bytes": 65536, "max_output_tokens": 512, "max_context_tokens": 4096 }
  ],
  "caller_identity": {
    "require_authenticated": true,
    "principals": [
      { "id": "op-1", "roles": ["operator"], "token_env": "GOTORCH_MCP_OP_TOKEN" }
    ]
  },
  "timeouts": { "mcp_request_timeout": "30s", "inference_timeout": "30s" },
  "concurrency": { "max_in_flight": 4, "max_queue_depth": 8 },
  "quotas": { "max_calls_per_caller_per_minute": 60, "max_concurrent_calls_per_caller": 2, "max_total_concurrent_calls": 4 },
  "retention": { "ttl": "10m", "max_retained_results": 1000 }
}
```

モデル選択は常に、これらの不透明エイリアスからイミュータブルなレジストリ revision への対応で行われます。呼び出し側指定のパスや URL は決して使われません。モデルレジストリ（`models.json`、スキーマ version 2）はオペレータがプロビジョニングした名前、バージョン、相対ディレクトリ、SHA-256 ダイジェスト付きアーティファクト、revision、記述メタデータを記録します。起動時、サーバーはレジストリディレクトリ内に含まれる GGUF アーティファクトのみをロードします（重み strictly、GGUF メタデータから束縛されるトークナイザ必須）。ロードに失敗したモデルは degraded と報告され、実行可能と広告されることはありません。他形式は検査のみです。

### 予算、認可、監査

- すべてのランタイム呼び出しは、そのツールのポリシーで許可された役割を持つ認証済み検証プリンシパルを要求します（デフォルト拒否）。プリンシパルのベアラートークンは、設定された環境変数（`token_env`）から起動時に一度だけ読み取られ、定数時間で比較され、起動時スナップショットです。ローテーションには制御された再起動が必要です。設定された `trusted_header` は、それを設定する信頼リバースプロキシの背後でのみ尊重されます。stdio では、オペレータが起動した子プロセス用に `GOTORCH_MCP_STDIO_CALLER` を設定済みプリンシパル ID に明示しない限りプリンシパルはありません。
- 推論の前後で、サーバーはプロンプトのバイト上限、`max_output_tokens`、モデルコンテキスト上限、推論/MCP タイムアウト、in-flight とキューの上限、モデルディスクリプタから導出される実行ごとのワークスペース予約、呼び出し側ごと/全体のアドミッションクォータを強制します。キュー満杯や予算超過の呼び出しは、バックエンド詳細なしに汎用的に失敗します（`model runtime busy`、`inference timed out`、`inference cancelled`）。
- 生成は決定論的 greedy デコーディングです。呼び出し側はサンプリングパラメータ、バックエンド、ローダー、コードを選択できません。結果にはエイリアス、revision、実際に束縛されたバックエンドケイパビリティ、境界付き出力、`output_trust: untrusted_model_output`、トークン数、期間、終了理由が含まれます。モデル出力は信頼できないデータです。実行したりサーバーへの指示として扱ったりしないでください。
- ランタイム呼び出しごとに 1 件の redact 済み監査レコード（allow/deny、許可リストのエイリアス、プリンシパル ID、理由カテゴリ、モデル/revision 相関、期間、トークン数）が、TASK_21 のログ契約を通じて JSON 行として stderr に書かれます。プロンプト、completion、トークン、ヘッダー、ファイルパスは監査されません。

### 汎用クライアント例

クライアントのサポートは MCP リビジョンとトランスポートにより異なります。`tools/list` から開始してください。汎用 HTTP 形式（トークンはシェル環境から。実トークンをコミットしないでください）:

```bash
curl -s http://127.0.0.1:8080/mcp \
  -H 'Content-Type: application/json' \
  -H 'Accept: application/json' \
  -H 'MCP-Protocol-Version: 2026-07-28' \
  -H 'Mcp-Method: tools/call' \
  -H 'Mcp-Name: runtime_status' \
  -H "Authorization: Bearer $GOTORCH_MCP_OP_TOKEN" \
  -d '{"jsonrpc":"2.0","id":"1","method":"tools/call","params":{"_meta":{"io.modelcontextprotocol/protocolVersion":"2026-07-28","io.modelcontextprotocol/clientCapabilities":{}},"name":"runtime_status","arguments":{}}}'
```

### インシデント時のシャットダウン

`SIGINT`/`SIGTERM` は実行中のトランスポートリクエストをドレインし、その後ロード済みモデルを閉じます。最速の封じ込めは `-runtime-config` なしで再起動する（ランタイムツールが消えます）、またはオペレータ設定でエイリアスとプリンシパルを削除/失効して再起動することです。設定とトークンは起動時スナップショットであり、編集がライブに適用されることはありません。

### 制限

- 同期呼び出しのみ。バックグラウンドジョブ、結果取得、ストリーミングトークン、バッチ API、呼び出し側選択のサンプリング/バックエンドはありません。
- 推論を実行できるのは、オペレータがプロビジョニングし起動時に strictly ロードされる GGUF モデルのみです。それ以外は静かにフォールバックせず、unavailable/degraded として明示的に失敗します。
- 実行ごとのワークスペース予約は、ランタイムアドミッションパスが強制するディスクリプタ由来の見積もりであり、正確なメモリ測定ではありません。
- この面の実チェックポイントパリティは env ゲートの資格確認（`GOTORCH_MCP_TEST_GGUF`）です。固定フィクスチャのない通常 CI ではスキップされます。ネイティブ Linux 実行の証拠は push 時の CI マトリクスから得られます。

## 関連項目

- [ルートパッケージ](root.md)
- [`workflow` パッケージ](workflow.md)
- [利用ガイド索引](README.md)
