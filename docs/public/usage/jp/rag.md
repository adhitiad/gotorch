# `rag` パッケージ

> ステータス: `Implemented（実装済み）` · インポート: `github.com/adhitiad/gotorch/src/rag`

## 概要

`rag` は RAG の検索側を提供します。モデル/バージョン/次元/メトリクスのメタデータを備えた
埋め込み契約、メタデータフィルタと決定的な順序付けを備えた Pure Go の exact
ベクトルインデックス（コサイン/ドット積）、そしてクエリを埋め込み、検索前に互換性を
チェックし、明示的な検索予算を適用する `Retriever`（オプションのリランキング付き）です。

## 使い方

```go
package main

import (
	"context"
	"fmt"

	"github.com/adhitiad/gotorch/src/rag"
)

func main() {
	idx, err := rag.NewExactIndex(2, rag.MetricCosine)
	if err != nil {
		panic(err)
	}
	ctx := context.Background()
	_ = idx.Upsert(ctx, rag.VectorRecord{ID: "a", Vector: []float32{1, 0}})
	_ = idx.Upsert(ctx, rag.VectorRecord{ID: "b", Vector: []float32{0, 1}})
	hits, err := idx.Search(ctx, []float32{1, 0}, rag.SearchOptions{TopK: 1})
	if err != nil {
		panic(err)
	}
	fmt.Printf("%s %.2f\n", hits[0].ID, hits[0].Score) // a 1.00
}
```

完全なパイプラインでは、`rag.Embedder` を実装（または `rag.FuncEmbedder` を使用）し、
`rag.IndexTexts` でテキストをインデックスし、`rag.Retriever` でクエリしてください。

## 契約

- `EmbeddingMetadata`（モデル、バージョン、次元、メトリクス）は検証されます。
  ストアに対する次元/メトリクスの不一致は検索**前に**失敗します。
- `ExactIndex` は、次元違い、非有限値、および（コサインの場合）ゼロベクトルを
  upsert とクエリの両方で拒否します。ドット積メトリクスはゼロベクトルを許可します。
- 結果は決定的です。スコア降順、次にレコード ID 昇順がタイブレーカーとなります。
  `TopK` は 0 の場合デフォルト 10 です。
- 検索予算は明示的です。`MaxTopK` はより大きな要求を拒否し、`MaxScanned` は
  スキャン予算を超える候補集合を、黙って部分的な結果を返さずに拒否します。
- `HashEmbedder` はテスト/フィクスチャ専用の決定的リファレンス埋め込みであり、
  意味的な埋め込みモデルではありません。
- 取り込み（`Ingest`/`DocumentStore`）は、UTF-8 のプレーンテキストと Markdown のみを
  許容し、埋め込み前にソース/チャンク/件数の制限を適用し、スパンとダイジェストが
  特定のソースリビジョンに遡れる決定的なチャンクを生成します。同一内容の再取り込みは
  同じリビジョンに重複排除され、削除によりリビジョンとチャンクが消えます
  （外部ベクトルの削除は呼び出し側の責任です）。

- 構成：`Runnable` パイプライン（`Pipe`/`Parallel`）と `RAGChain`（検索 → ラベル付きコンテキストのプロンプト → モデル → パース）により、構造化引用、証拠なしでの棄権、制限付き会話メモリ、テキスト/JSON 出力パーサを提供します。検索テキストはラベル付きの信頼できないデータとして組み立てられ、指示として扱われません。

- 品質とグラウンディングのヘルパー：検索フィクスチャ用の `RecallAtK`/`PrecisionAtK`/`ReciprocalRank`/`DedupHits`、証拠の存在による `CheckGrounding`（supported/unsupported/abstained。主張ごとの含意判定ではありません）、回答が返される/記憶される前に成功しなければならないアプリケーション検証 `RAGChain.ValidateAnswer`。

- 実行可能なドキュメント根拠付きの例：`go run ./cmd/examples rag` は制限付きドキュメントを取り込み、チャンクを索引し、構造化引用とグラウンディング状態付きで `RAGChain` 経由で回答します — 完全にローカルであり、例の字句埋め込みは本番モデルの埋め込みと同じ `Embedder` アダプタポイント経由で供給されます。`ChainEvent.SafeDescription` はログ安全な chain イベント形式です（段階/ヒット数/エラー有無のみ）。エンジン側の `workflow` イベント/インスペクションもペイロードを含みません。
- マルチテナントの責任：テナント ID とメタデータフィルタはアプリケーションが供給します（`Retriever` フィルタ / `DocumentStore` のテナントチェック）。ライブラリは与えられたデータのスコープを適用しますが、ユーザー認証や資格情報の提供は行いません。

## 制限

- 出荷される取り込みはプレーンテキストと Markdown のみです。他の形式には
  独自のパーサーとセキュリティ制限が先に必要です。`DocumentStore` は
  インメモリのリファレンスストレージであり、永続化はアプリケーションアダプタの
  責任です。
- 対応する TASK_14 エンコーダアーキテクチャのバインディングはまだ出荷されていません。
  ローカルモデル埋め込みとリモートプロバイダは `FuncEmbedder` または
  アプリケーション実装のカスタム `Embedder` を通じて入ります。
- 近似インデックスや外部ベクトルデータベースはまだ出荷されていません。今後の
  アダプタは同じ `VectorStore` 契約をケイパビリティチェックの背後に実装します。
- 検索品質は供給される埋め込みに完全に依存します。

## 関連項目

- [`workflow` パッケージ](workflow.md)
- [`inference` パッケージ](inference.md)
- [`data` パッケージ](data.md)
