# `tpu` package

> Status: `Experimental` · Import: `github.com/adhitiad/gotorch/src/tpu`

## Summary

`tpu` provides the opt-in TPU adapter prototype: a reference `AdapterProvider` for the accelerator adapter registry. It declares TPU device capabilities (FP16, BF16, Int8, MatrixMultiply, SparseMatMul, EmbeddingLookup, DynamicShapes) and returns static reference descriptors for `tpu:0` and `tpu:1` without probing hardware or loading a vendor SDK.

## Usage

```go
package main

import (
	"context"

	"github.com/adhitiad/gotorch/src/accelerator"
	"github.com/adhitiad/gotorch/src/tpu"
	"github.com/adhitiad/gotorch/src/platform"
)

func main() {
	// Register the TPU adapter explicitly
	registry := &accelerator.AdapterRegistry{}
	if err := registry.Register(tpu.TPURegistration()); err != nil {
		panic(err)
	}

	// Discover TPU devices with opt-in build tag
	opts := accelerator.AdapterDiscoveryOptions{
		Runtime:               platform.Current(),
		AllowedAdapterBuildTags: []accelerator.AdapterBuildTag{accelerator.AdapterBuildTag("gotorch_tpu")},
	}
	result, err := registry.Discover(context.Background(), opts)
	if err != nil {
		panic(err)
	}
	_ = result
}
```

## Contracts

- Requires `gotorch_tpu` build tag; without it `NewTPUAdapter()` returns `nil`.
- `Discover` never fails due to missing SDK — returns empty slice instead.
- Device descriptors declare capabilities: FP16, BF16, Int8, MatrixMultiply, SparseMatMul, EmbeddingLookup, DynamicShapes.
- Reference runtime/driver versions: `tpu-v2` / `ref-1.0`.

## Limitations

- The package does not execute TPU kernels, probe hardware, or load a vendor runtime.
- It is a reference prototype for testing adapter contract integration.
- Mixed precision and quantized dtypes (Int4) are not declared in this prototype.

## See also

- [`accelerator` package](../accelerator.md)
- [TPU adapter guide](../../guides/TPU_ADAPTER.md)