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
      "max_input_bytes": 65536, "max_output_tokens": 512, "max_context_tokens": 4096 },
    { "name": "get_runtime_health", "enabled": true, "authorized_roles": ["operator"] },
    { "name": "get_runtime_metrics", "enabled": true, "authorized_roles": ["operator"] },
    { "name": "get_inference_run_summary", "enabled": true, "authorized_roles": ["operator"] },
    { "name": "list_runtime_events", "enabled": true, "authorized_roles": ["operator"] },
    { "name": "get_slo_summary", "enabled": true, "authorized_roles": ["operator"] }
  ],
  "slo_definitions": [
    { "name": "tool_error_rate", "kind": "error_rate", "description": "Tool calls ending in error divided by completed outcomes.", "metric_name": "gotorch_tool_calls_total", "objective": 0.01, "window_seconds": 3600 }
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

### 可観測性ツール（TASK_47）

同じ `-runtime-config` の有効化により、読み取り専用の可観測性ツールが 5 つ追加で公開されます。これらは既存の TASK_21 契約（`src/observability`）をこのプロセスへ投影したものであり、新しいテレメトリパイプライン、エクスホータ、ダッシュボード、監視データベースはありません。また、メトリクスをリセットしたり、SLO やポリシーを変更したり、プロファイルを有効化したり、その他の方法でランタイムを変更するツールもありません。検査ツールと同様に、これらは最新の `tools/list` パスでのみ告知され、レガシーパスでは決して告知されません。各呼び出しには、そのツールのポリシーで許可されたロールを持つ同じ検証済みプリンシパルが必要です（デフォルト拒否。上記の例のように必要な 5 つの `tool_policies` エントリを追加してください）。

| ツール | 目的 | スコープ |
| --- | --- | --- |
| `get_runtime_health` | 呼び出し時に収集される TASK_21 ヘルススナップショット：生存性、即応性、導出された状態/理由、goroutine、プラットフォームが提供する場合はファイル記述子、ストレージマッピング、測定済み推論キュー深度 | プロセス全体の集計、ロールゲート |
| `get_runtime_metrics` | このプロセスが記録する 3 つのメトリクスの限定サマリー（下記）：種類、単位、集計、可用性、系列 | プロセス全体の集計、ロールゲート |
| `get_inference_run_summary` | 呼び出し側自身の過去の制限付き実行のメタデータのみのサマリー（同期応答の `run_id`） | 呼び出し側スコープ |
| `list_runtime_events` | 呼び出し側自身の最近の redact 済みランタイム監査イベント、新しい順、`limit`（デフォルト 20、最大 50）と `offset`（最大 256） | 呼び出し側スコープ |
| `get_slo_summary` | `slo_definitions` で宣言された SLO のみ（最大 16、起動時検証）を現在のスナップショットに対して評価 | プロセス全体の集計、ロールゲート |

ヘルス投影では、ワーカー、セッション、キャッシュの次元を意図的に省略します：このプロセスはそのいずれも所有していないため、測定済みゼロとして報告されることはありません。ファイル記述子数には明示的な `available` フラグが付きます（Linux のみ）。

メトリクスはプロセス起動以来の累積（スライディングウィンドウはありません）であり、レートではありません。固定された許可リストは正確に次のとおりです。

| メトリクス | 種類 / 単位 | 集計 | ラベル |
| --- | --- | --- | --- |
| `gotorch_generation_tokens_total` | カウンタ / トークン | 累積合計 | `kind=decode` のみ（prefill は決して推定されません） |
| `gotorch_tool_calls_total` | カウンタ / 呼び出し | 累積合計 | `outcome=success\|error\|cancelled\|denied` |
| `gotorch_tool_duration_seconds` | ヒストグラム / 秒 | 累積分布（count、sum、生のバケットカウント） | 上記のとおり `outcome=...` |

記録済み系列のないメトリクスは `available=false` と報告され、これは記録済みのゼロとは区別されます。メトリクス名、ラベルセレクタ、PromQL、その他のクエリ構文は受け付けられません。呼び出し自体はスナップショットの後に記録されるため、メトリクス応答に自身の呼び出しが含まれることは決してありません。その他の TASK_21 カタログメトリクス（ゲートウェイ、ワーカー RPC、検索など）はこのプロセスでは記録されず、ここでは告知されません。

実行サマリーには、呼び出し時に既に生成されたメタデータのみが含まれます：エイリアス、モデル名/リビジョン、実際にバインドされたバックエンド、開始/終了時刻、期間、利用可能な場合のトークン数、出力トークン上限、完了理由、失敗時の安定した TASK_21 エラーカテゴリです。失敗した実行もメタデータのみで記録されますが、エラー応答は上記の汎用テキストのままで、`run_id` は含まれません。保持は `retention` 設定に従います（`ttl` の掃除と `max_retained_results`、1〜1024 にクランプし、最古から退避）。保持はインメモリのみであり、再起動で実行サマリーとイベントはすべて消えます。未知、期限切れ、形式不正、他者の実行 ID は区別できません。

`list_runtime_events` は呼び出し側自身の監査レコードのみを返します。これらは保存前に TASK_21 ロガーで redact 済みです（同じレコードは引き続き JSON 行として stderr に書き込まれます）。投影されるフィールドは、時刻、レベル、メッセージ、ステージ、状態、エラーカテゴリ、期間、および許可リスト内の監査フィールド `tool`、`decision`、`reason`、`alias`、`tokens_generated` です。これは汎用ログブラウザではありません：フィルター、全文検索、トレース照会、他者のイベントはありません。

`get_slo_summary` はオペレータが宣言した SLO のみを評価します。TASK_21 の `ReferenceSLOs()` の例は自動では公開されません。必要なものは `slo_definitions` に明示的にコピーしてください。各結果には、状態（`met`、`breached`、`insufficient_data`）、データが十分な場合の測定値、目標値、単位、設定された `window_seconds` の意図、測定ソース（`metrics`、`health`、`memory`）が含まれます。評価器はスナップショットをそのまま評価します：プロセス起動以来の累積メトリクスに、時点のヘルス/メモリを組み合わせます。設定されたウィンドウはデプロイの意図であり、測定されたローリングウィンドウではありません。データが欠落または不足している場合は常に `insufficient_data` であり、`met` になることは決してありません。このプロセスが測定できないメモリコンポーネント（KV キャッシュ、ワークスペース）はゼロではなく unavailable のままです。宣言された SLO がない場合、このツールは `available=false` と明示的な理由とともに成功します。

5 つのツールすべてのプライバシー境界：プロンプト、completion、ドキュメント内容、ツールペイロードは含まれません。トークン、資格情報、ヘッダー、生の環境変数も含まれません。ファイルシステムパス、ホストの詳細（上記のヘルスカウントを除く）、呼び出し側をまたいだ実行/イベントへのアクセスもありません。クエリは短い同期読み取りです。ただし、`memory_budget` SLO が宣言されている場合の SLO サマリーは、その呼び出しのために時点メモリプロファイルを収集します（文書化された `ReadMemStats` コスト付き）。そのような SLO がなければメモリ収集は行われません。

## 関連項目

- [ルートパッケージ](root.md)
- [`workflow` パッケージ](workflow.md)
- [利用ガイド索引](README.md)
