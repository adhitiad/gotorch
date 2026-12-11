# `inference` 包

> 状态：`Implemented（已实现）` · 导入路径：`github.com/adhitiad/gotorch/src/inference` · 迭代：the training and inference runtime

## 概述

`inference` 提供 session 生命周期，用有限的 worker pool 并发服务请求。单请求使用 `Session`，由 `BatchInferFunc` 合并的请求使用 `BatchSession`。

## 用法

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

## 契约

- `NewSession(maxWorkers, maxQueue, infer)` 会拒绝非法的 worker 数量或队列容量。
- `Start(ctx)` 必须在 `Submit` 之前调用；`Stop` 和 `Close` 是幂等的。
- `Submit` 返回结果 channel；调用方必须读取该 channel 或取消 `ctx`。
- `InferFunc` 在固定 worker pool 上运行。函数返回的错误通过 `Result.Err` 传递，而不是 panic。
- `BatchSession` 按 `BatchConfig` 将多个请求合并为一次 `BatchInferFunc` 调用。

## 限制

- session 不加载模型，也不做分词；二者由注入的 `infer`/`batchInfer` 负责。
- 结果 channel 并非无界缓冲；其容量跟随 `maxQueue`。
- 尚无请求优先级、单请求超时或内置延迟指标。

## 运行时与服务规划（实验性）

`inference` 还提供用于受限模型服务的运行时原语：

- `ModelRuntime` 管理 `new -> loading -> validating -> preparing -> warming_up -> ready -> draining -> closed` 生命周期、并发/队列上限、工作区计量、取消以及标识/能力快照。
- `TextGenerator` 在注入的 `ForwardFn` 上执行离线 token 生成。
- `LoadTextModelBundle` 端到端加载已声明的 decoder-only GoTorch/Hugging Face bundle（manifest/config/generation metadata、严格的 safetensors 权重、tokenizer 资源）并返回可用的 `TextGenerator`。bundle 路径使用增量 KV-state 前向，并将每流状态镜像到 `generation.KVCache`；由于绝对位置无法平移，会拒绝 `CacheEvictionOldest`，cache/context 限制仍会生效。
- `RequestScheduler` 提供有界 FIFO 请求准入、最大等待时间和取消。
- `ResolveServingPlan` 根据显式的 `BackendPolicy` 选择 `compute.Backend`，校验不支持的操作，记录回退原因，并对诊断分类（`cpu_reference`、`cpu_simd`、`cpu_blas`、`gpu_reference`、`real_device`）。`gpu_reference` 是主机内存参考路径，绝不会报告为硬件加速。
- `ArtifactFingerprint` 与 `ArtifactCache` 提供确定性的模型/形状/后端指纹和有界元数据缓存。

这些 API 是实验性的：bundle 加载仅限已声明的 decoder-only interop 子集，bundle 路径以 eager 方式执行且不使用编译器缓存，也不声称后端或量化加速。

## 模型兼容性矩阵（基于证据）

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

注：仅按能力标注状态；接口/mock 不构成提升依据。

## 参见

- [`generation` 包](generation.md)
- [服务 API 契约](../../guides/SERVING_API.md)
- [`training` 包](training.md)
- [`cmd/inference` 示例](cmd-inference.md)
