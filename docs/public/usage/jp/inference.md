# `inference` パッケージ

> ステータス: `Implemented（実装済み）` · インポート: `github.com/adhitiad/gotorch/src/inference`

## 概要

`inference` は有限の worker プールでリクエストを並行処理するためのセッションライフサイクルを提供します。単一リクエスト用の `Session` と、`BatchInferFunc` で結合されたリクエスト用の `BatchSession` があります。

## 使い方

```go
package main

import (
	"context"
	"errors"
	"fmt"

	"github.com/adhitiad/gotorch/src/inference"
)

func main() {
	ctx := context.Background()

	session, err := inference.NewSession(2, 4, func(ctx context.Context, input any) (any, error) {
 value, ok := input.(int)
 if !ok {
 return nil, errors.New("input bukan int")
 }
 return value * value, nil
	})
	if err != nil {
 panic(err)
	}
	if err := session.Start(ctx); err != nil {
 panic(err)
	}
	defer session.Close()

	results, err := session.Submit(ctx, 7)
	if err != nil {
 panic(err)
	}
	result := <-results
	fmt.Println(result.ID, result.Data, result.Err)
	fmt.Println(session.Status, session.IsRunning(), session.Stats)

	if err := session.Stop; err != nil {
 panic(err)
	}

	config := inference.DefaultBatchConfig()
	if err := config.Validate; err != nil {
 panic(err)
	}
	batch, err := inference.NewBatchSession(config, func(ctx context.Context, requests []inference.BatchRequest) (inference.BatchResult, error) {
 return inference.BatchResult{}, nil
	})
	if err != nil {
 panic(err)
	}
	defer batch.Close()
	fmt.Println(batch.Status)
}
```

## 契約

- `NewSession(maxWorkers, maxQueue, infer)` は不正な worker 数やキュー容量を拒否します。
- `Start(ctx)` は `Submit` の前に呼ばなければなりません。`Stop` と `Close` は冪等です。
- `Submit` は結果チャネルを返します。呼び出し側はチャネルを読み取るか、`ctx` をキャンセルしなければなりません。
- `InferFunc` は固定の worker プール上で実行されます。関数からのエラーは panic ではなく `Result.Err` を通じて渡されます。
- `BatchSession` は `BatchConfig` に従って複数のリクエストを 1 回の `BatchInferFunc` 呼び出しにまとめます。

## 制限

- セッションはモデルを読み込まず、トークナイズも行いません。その両方は注入された `infer` / `batchInfer` の責任です。
- 結果チャネルは無制限にバッファリングされません。容量は `maxQueue` に従います。
- リクエストの優先度、リクエスト単位のタイムアウト、組み込みのレイテンシ指標はまだありません。

## ランタイムとサービング計画（実験的）

`inference` は限られたモデルサービング向けのランタイムプリミティブも提供します。

- `ModelRuntime` は `new -> loading -> validating -> preparing -> warming_up -> ready -> draining -> closed` のライフサイクル、in-flight/キューの上限、ワークスペース計上、キャンセル、識別子/機能のスナップショットを管理します。
- `TextGenerator` は注入された `ForwardFn` 上でオフラインのトークン生成を実行します。
- `LoadTextModelBundle` は宣言済みの decoder-only GoTorch/Hugging Face bundle（manifest/config/generation metadata、厳密な safetensors 重み、tokenizer assets）をエンドツーエンドで読み込み、利用可能な `TextGenerator` を返します。bundle path は増分 KV-state forward を使用し、ストリームごとの state を `generation.KVCache` にミラーします。絶対位置をずらせないため `CacheEvictionOldest` は拒否し、cache/context 制限は引き続き適用されます。
- `RequestScheduler` は上限付き FIFO のリクエスト受け入れ、最大待機時間、キャンセルを提供します。
- `ResolveServingPlan` は明示的な `BackendPolicy` から `compute.Backend` を選択し、未対応の操作を検証し、フォールバック理由を記録し、診断を分類します（`cpu_reference`、`cpu_simd`、`cpu_blas`、`gpu_reference`、`real_device`）。`gpu_reference` はホストメモリの参照経路であり、ハードウェア高速化として報告されることはありません。
- `ArtifactFingerprint` と `ArtifactCache` は決定論的なモデル/形状/バックエンドのフィンガープリントと上限付きメタデータキャッシュを提供します。

これらの API は実験的です。バンドル読み込みは宣言済みの decoder-only interop サブセットに限定され、bundle path はコンパイラキャッシュを使わず eager に実行され、バックエンドや量子化の高速化は主張しません。

## モデル互換性マトリクス（証拠ベース）

| Capability | Status | Evidence / scope | Known limitations |
|---|---|---|---|
| GGUF decoder-only (small F32 fixture, tokenizer bind) load/bind/infer/unload | Verified (local, Pure Go) | `TestT18LoadBindInferUnload`, `TestT18RuntimeLifecycle`, `TestT18NoStaleHandle` | Small F32 fixture; not a production/other-architecture claim. |
| GGUF mapped weights cold/warm + concurrent sessions | Verified (local) | `TestT18MappedWeightsColdWarm` | Local result; not multi-host evidence. |
| GGUF cancellation / KV-cache budget | Verified (local) | `TestT18Cancellation`, `TestT18KVCacheBudget` | Budget exercised on small fixture. |
| ONNX QDQ (`QuantizeLinear` -> `DequantizeLinear`, opset 13) parse/validate/execute | Verified (local, Pure Go) | `TestT18ONNXParseVerify`, `TestT18ONNXArtifactVerify`, `TestT18ONNXQuantizedOutputQuality` (tol 1e-6) | Limited QDQ subset; not full ONNX coverage. |
| Real-world quantized GGUF quality vs reference | Not verified | - | Needs pinned model/fixture + declared tolerance. |
| Gateway chat/stream/embed (local in-process) | Verified (local) | `TestT18GatewayLocal/Stream/Embed/Concurrency` | Not multi-node evidence. |
| Gateway fault injection (worker loss/timeout/slow stream/corrupted metadata/queue saturation) | Verified (local) | `TestT18GatewayWorkerLoss/NetworkPartition/SlowStream/CorruptedMetadata/QueueSaturation` | Local simulation; real cross-host network partition open. |
| Gateway loopback multi-process + mTLS | Verified (loopback) | `TestMultiprocessGatewayAndWorker`, `TestMultiprocessMTLSWorkerProcess` | Loopback is not separate-host evidence. |
| Gateway separate-host multi-node | Not verified | Harness: `TestMultihostWorkerOptIn`, `.github/scripts/gateway-multihost-verify.{ps1,sh}` | Requires second host + separate-host evidence. |
| RAG ingest/retrieve/grounded/citation/tenant filter | Verified (local, deterministic) | `TestT18RagIngestRetrieveGrounded`, `TestT18RagTenantFilters`, `TestT18RagStaleRevision` | Deterministic test embedder; not production embedding quality claim. |
| RAG recall@k/precision@k/ranking | Verified (pinned corpus) | `TestT18RAGRecallPrecision` | Small pinned corpus; not production RAG benchmark. |

注: ステータスは能力単位。interface/mock だけで昇格しません。

## 関連項目

- [`generation` パッケージ](generation.md)
- [サービング API コントラクト](../../guides/SERVING_API.md)
- [`training` パッケージ](training.md)
- [`cmd/inference` の例](cmd-inference.md)
