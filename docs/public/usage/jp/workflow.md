# `workflow` パッケージ

> ステータス: `Implemented（実装済み）` · インポート: `github.com/adhitiad/gotorch/src/workflow`

## 概要

`workflow` はイミュータブルな型付きワークフロー定義、決定的な DAG 検証と順序付け、
および run ごとの予算、条件分岐、制限付き繰り返し、トレースイベント、キャンセルを備えた
ローカルなインプロセス実行エンジンを提供します。モデル、検索、ツールの実行は
アプリケーションが用意するハンドラが行い、エンジン自体はモデルパーサーや
カーネルを持ちません。

## 使い方

```go
package main

import (
	"context"
	"fmt"

	"github.com/adhitiad/gotorch/src/workflow"
)

func main() {
	def := &workflow.Definition{
		Name:    "greet",
		Version: "1",
		Nodes: []workflow.Node{
			{
				ID: "up", Kind: workflow.NodeTransform, Version: "1", OutputType: "string",
				Handler: workflow.TransformFunc(func(in workflow.NodeInput) (any, error) {
					return in.WorkflowInput.(string) + "!", nil
				}),
			},
			{
				ID: "resp", Kind: workflow.NodeResponse, Version: "1",
				DependsOn: []string{"up"}, InputType: "string", Handler: workflow.ResponseHandler,
			},
		},
	}
	run, err := workflow.NewEngine().Run(context.Background(), def, "hello", workflow.RunOptions{})
	if err != nil {
		panic(err)
	}
	fmt.Println(run.Result) // hello!
}
```

## 契約

- `Definition.Validate` はノード ID の重複、未知の kind や依存先、ハンドラの無いノード、
  プロデューサの `OutputType` とコンシューマの `InputType` の不一致、無効な `When` ゲーティング、
  1 未満の繰り返し、依存サイクルを拒否します。
- `TopologicalOrder` は決定的です。実行可能なノードの中では辞書順で最小の ID が
  先に実行されます。
- `When` を持つノードは、条件ノード（`DependsOn` に列挙必須）が期待する bool を
  生成した場合にのみ実行されます。そうでない場合はスキップされ、下流の入力では
  その依存先が `nil` として見えます。
- `Repeat.Count` がノードごとの反復を制限します。各反復は 1 ステップとして数えられ、
  モデル呼び出しはハンドラ実行前にアトミックに予約されます。
- 予算（`MaxSteps`、`MaxModelCalls`、`MaxTokens`、`MaxElapsed`、`MaxConcurrent`、
  `MaxOutputBytes`）を超えると run は `errs.ErrResourceExhausted` をラップしたエラーで停止します。
  モデルノードは `ModelResult` を返してトークン使用量を報告できます。
- ハンドラの失敗は原因をラップした `*RunError`（ノード ID + ステップ）として返されます。
  コンテキストのキャンセルはキャンセル済みの run ステータスを生みます。
- `Start`/`Resume` はノード境界で run 状態をチェックポイントします。完了したノードは
  再実行されず、カウンタは累積され、チェックポイント封筒はスキーマバージョンと
  ダイジェストで検証され、テナント不一致は拒否されます。インメモリ
  `CheckpointStore` は tenant+run ごとに最新のチェックポイントを保持し（履歴数は
  設定可能）、完了した run はチェックポイントを削除します。チェックポイントされる
  run のノード出力は JSON シリアライズ可能である必要があります。

- ツールは型付き契約（名前/バージョン、入出力型、必須ケイパビリティと
  シークレットスコープ、タイムアウト、並行数、結果上限、冪等性クラス）を備えた
  `ToolRegistry` に登録します。run ごとの `ToolPolicy` がツールを許可リストに載せ、
  ケイパビリティ/スコープ/テナントを付与します。未登録または未承認の呼び出しは
  ハンドラ実行前に拒否されます。リトライは `retry_safe`/`keyed` ツールのみ許可され、
  ツールごとのレート制限と出力検証が適用されます。ハンドラはインプロセスで動き、
  レジストリはポリシーゲートでありサンドボックスではありません。`HTTPToolHandler` は
  許可リストのホストへの https のみを話し、レスポンスサイズが制限されます。

- ストリーミングとインスペクション：`Engine.Stream` は workflow をバックグラウンドで実行し、すべての trace イベントを制限付きチャネル経由で転送します（`RunStream`、`RunStream.Cancel` でキャンセル可能）。`Definition.Inspect` と `Run.Inspect` はペイロードを含まない構造的サマリーを返します。イベントはカテゴリ化され（種別ごとの `node` start/finish/skipped/error — model、retrieval、tool、transform — に加え、`budget` 拒否と `terminal` イベント。一時停止されたセグメントは `paused` イベントで終わります）、`TraceEvent.SafeLogLine` は構造フィールドのみを出力します。プロンプト、ドキュメント、tool 引数、モデル出力、シークレットがイベント、インスペクション、安全なログ行にデフォルトで現れることはありません。実行可能な例：`go run ./cmd/examples workflow`。
- ローカル専用とマルチテナントの責任：エンジンはインプロセスであり、ネットワークやホステッドサービスは使いません。handler、checkpoint store、embedder はアプリケーションアダプタです。テナント識別は呼び出し側が供給し（`RunOptions.TenantID` / `ToolPolicy.TenantID`）、エンジン/レジストリが適用しますが、認証、シークレットの提供、永続化の選択はアプリケーションの責任です。

## 制限

- このパッケージはグラフ/エンジンの中核と checkpoint/resume、およびツール
  レジストリ/ポリシー（TASK_16 T16.1–T16.3）です。RAG の取り込み/検索
  バインディング（T16.4–T16.6）はまだ含まれていません。
- ループはノードごとの制限付きアンロール反復であり、グラフのバックエッジではありません。
  循環依存は常に拒否されます。
- run 予算はワークフローレベルのリソース（ステップ、トークン、推定出力バイト）を数えます。
  モデル/セッション実行内部の `memory.Budget` によるバイト会計の代替ではありません。
- `MaxConcurrent` が 1 を超えるとノードはレベルごとに並行実行されます。トレースの
  連番はイベントごとに決定的ですが、`OnEvent` コールバックの呼び出し順は
  連番順と異なる場合があります。

## 関連項目

- [`inference` パッケージ](inference.md)
- [`memory` パッケージ](memory.md)
- [`storage` パッケージ](storage.md)
- [メモリモデル](../../guides/MEMORY_MODEL.md)
