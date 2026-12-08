# `inference` package

> Status: `Implemented` · Import: `github.com/adhitiad/gotorch/src/inference`

## Summary

`inference` provides a session lifecycle for serving requests concurrently with a bounded worker pool. `Session` handles one request at a time and `BatchSession` handles requests combined by `BatchInferFunc`.

## Usage

```go
package main

import (
	"context"
	"errors"
	"fmt"

	"github.com/adhitiad/gotorch/src/inference"
)

func main {
	ctx := context.Background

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
	defer session.Close

	results, err := session.Submit(ctx, 7)
	if err != nil {
 panic(err)
	}
	result := <-results
	fmt.Println(result.ID, result.Data, result.Err)
	fmt.Println(session.Status, session.IsRunning, session.Stats)

	if err := session.Stop; err != nil {
 panic(err)
	}

	config := inference.DefaultBatchConfig
	if err := config.Validate; err != nil {
 panic(err)
	}
	batch, err := inference.NewBatchSession(config, func(ctx context.Context, requests []inference.BatchRequest) (inference.BatchResult, error) {
 return inference.BatchResult{}, nil
	})
	if err != nil {
 panic(err)
	}
	defer batch.Close
	fmt.Println(batch.Status)
}
```

## Contracts

- `NewSession(maxWorkers, maxQueue, infer)` rejects invalid worker counts or queue capacities.
- `Start(ctx)` must be called before `Submit`; `Stop` and `Close` are idempotent.
- `Submit` returns a result channel; the caller must read the channel or cancel `ctx`.
- `InferFunc` runs on a fixed worker pool. Errors from the function are delivered through `Result.Err`, not via panic.
- `BatchSession` combines multiple requests into one `BatchInferFunc` call according to `BatchConfig`.

## Limitations

- Sessions do not load models or perform tokenization; both are the responsibility of the injected `infer`/`batchInfer`.
- Result channels are not buffered without bound; capacity follows `maxQueue`.
- No request prioritization, per-request timeouts, or built-in latency metrics yet.

## Runtime and serving planning (experimental)

`inference` also provides runtime primitives for bounded model serving:

- `ModelRuntime` manages the `new -> loading -> validating -> preparing -> warming_up -> ready -> draining -> closed` lifecycle, in-flight/queue limits, workspace accounting, cancellation, and identity/capability snapshots.
- `TextGenerator` runs offline token generation over an injected `ForwardFn`.
- `LoadTextModelBundle` loads a declared decoder-only GoTorch/Hugging Face bundle end-to-end (manifest/config/generation metadata, strict safetensors weights, tokenizer assets) and returns a ready `TextGenerator`. Optional `TextBundleOptions.Quantize` applies post-load weight-only quantization to decoder-only Linear projectors (using quantized kernels). The current bundle path runs full forward over the token history (no internal transformer KV-cache reuse) and rejects `CacheEvictionOldest`; cache/context limits are still enforced.
- `RequestScheduler` provides bounded FIFO request admission with maximum wait and cancellation.
- `ResolveServingPlan` selects a `compute.Backend` from an explicit `BackendPolicy`, validates unsupported operations, records fallback reasons, and classifies diagnostics (`cpu_reference`, `cpu_simd`, `cpu_blas`, `gpu_reference`, `real_device`). `gpu_reference` is a host-memory reference path and is never reported as hardware accelerated.
- `ArtifactFingerprint` and `ArtifactCache` provide deterministic model/shape/backend fingerprints and a bounded metadata cache.

These APIs are experimental: bundle loading is limited to the declared decoder-only interop subset, compiled execution artifacts are not cached, and backend/quantization speedups are not claimed.

## Model compatibility matrix (P22/T18, evidence-backed)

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

Notes: status per capability only; no feature is promoted by interface/mock alone. See `docs/internal/planning/TASK_18_READINESS_REPORT.md` for passed/failed/skipped/unsupported.

## See also

- [`generation` package](generation.md)
- [Serving API contract](../../guides/SERVING_API.md)
- [`training` package](training.md)
- [`cmd/inference` example](cmd-inference.md)
