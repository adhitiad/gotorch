# `observability` パッケージ

> ステータス: `Implemented（実装済み）` · インポート: `github.com/adhitiad/gotorch/src/observability`

## 概要

ランタイム telemetry のための安定した相関識別子、payload を含まない
ライフサイクルイベント、安定したエラーカテゴリ、W3C トレース
コンテキスト伝播を提供します。このパッケージは契約の定義と検証のみを
行い、ネットワーク接続を開かず、環境変数を読み取らず、グローバルな
シンクも設置しません。

## 使い方

```bash
go doc github.com/adhitiad/gotorch/src/observability
go test ./src/observability -count=1
```

## 契約

`Correlation` は相関、リクエスト、セッション、テナント、モデルと
モデルリビジョン、ワークフロー実行、分散実行、ワーカーという任意の
境界付き識別子を保持します。上限と信頼できる設定元は
[Operability](../../guides/OPERABILITY.md) に記載されています。空の
フィールドはその次元が適用されないことを意味し、完全に空の相関も
有効なローカル動作です。

`Event` にはフリーテキストフィールドがないため、prompt、ドキュメント、
ツール payload、secret、生のエラーテキストを保持できません。ステージは
閉じた集合（`model.resolve`、`model.load`、`tokenize`、`prefill`、
`decode`、`retrieval`、`tool.execute`、`gateway.route`、`worker.rpc`、
`workflow.node`）で、ライフサイクル値は `start`、`finish`、`error`、
`cancelled`、`paused`、`skipped` です。

`Classify` はコア sentinel に対して `errors.Is` を使い、エラーを安定した
カテゴリへ割り当てます。未分類のエラーは `internal` になり、エラー
テキストが解析されることはありません。パッケージ固有の sentinel は、
所有パッケージが同じ閉じたカテゴリ集合へ割り当てます。

伝播には `X-Correlation-Id`、`X-Request-Id`、および W3C `traceparent`
（バージョン 00）のみを使用します。テナントとワーカーの識別情報が
クライアントヘッダーから受け入れられることはありません。
`tracestate` は転送されません。

`Registry` は任意のインプロセス collector で、型付きの counter、gauge、
histogram を収集します。`RegisterDefaults` は load、queue、
prefill/decode、cache、memory、retrieval、tool、gateway、worker RPC、
workflow の標準カタログを登録します。series 数は既定で制限され
（1024）、label 値は登録された閉じた集合のいずれかでなければならず、
export は任意です。nil exporter や nil registry は no-op であり、
`PrometheusExporter` はアプリケーション所有の `io.Writer` へのみ
書き込みます。

`Tracer` は payload を含まない span を、呼び出し元が設置する
`SpanRecorder` へ記録します（ローカルの有界な検査には
`MemoryRecorder`）。span は gateway の解決とルーティング、worker RPC
のクライアントとサーバー、モデルロード、トークナイズ、prefill/decode
の forward 呼び出し、retrieval、tool 実行に配線されています。nil tracer
は span を開始しません。レコードにはステージ時間、結果、安定した
エラーカテゴリ、コンテキストの締切が含まれ、内容は決して含まれません。

`Logger` はイベントと span を redaction 済みの構造化レコードへ変換し、
`LogSink`（`JSONSink`、`SlogSink`、有界な `AsyncSink`）へ送ります。
エラーテキストは分類のみされ、記録されることはありません。機密
フィールドは `[REDACTED]` になり、sink の障害と panic は呼び出し元へ
伝播せず、計数されます。

`CollectHealth` は liveness、readiness、degraded、draining を別軸で
持つ有界な snapshot を構築し、goroutine、ファイル記述子、mapping、
cache、queue、session、worker の計数を含みます。`CaptureProfile` は
明示的な上限内で CPU、heap、goroutine プロファイルを opt-in で
書き出します。

`CollectMemoryProfile` は heap、resident set、mapped virtual bytes、
virtual size、KV cache、workspace を、コンポーネントごとの
measured/estimated/unavailable な来歴付きで相関させます。
`MemorySampler` は呼び出し元が選んだ間隔で有界なサンプルを保持し、
`SummarizeSpans` は span のタイムスタンプからロード時間、TTFT、
トークン間レイテンシを導出します。

`EvaluateSLOs` と `AlertEvaluator` は snapshot を SLO 状態と
pending/firing/resolved な alert 信号へ変換します。閾値は deployment
所有です。`WebhookExporter` は Prometheus テキスト exporter の横に
任意の JSON push 経路を追加します。どちらも必須ではありません。

`cmd/gotorch-mcp` の読み取り専用 MCP 面（TASK_47）は、これらの契約を認可された呼び出し元へ投影します：`CollectHealth` によるヘルススナップショット、そのプロセスが実際に記録するメトリクスの限定サマリー、呼び出し側スコープの実行および監査イベントメタデータ、そしてオペレータが宣言した SLO のみの評価です。エクスホータや第 2 のテレメトリストアは追加されません。正確なツール、ロール、ウィンドウ、保持、プライバシー境界については [`cmd/gotorch-mcp` の利用ガイド](cmd-gotorch-mcp.md) を参照してください。

## 検証

```bash
go test ./src/observability -count=1
```

## 関連

- `inspect`、`gateway`、`distributed`、`workflow`
- [Operability](../../guides/OPERABILITY.md)
- [公開ドキュメント索引](../../README.md)
