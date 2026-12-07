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

## See also

- [`generation` package](generation.md)
- [Serving API contract](../../guides/SERVING_API.md)
- [`training` package](training.md)
- [`cmd/inference` example](cmd-inference.md)
