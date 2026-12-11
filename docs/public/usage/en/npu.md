# `npu` package

> Status: `Experimental` · Import: `github.com/adhitiad/gotorch/src/npu`

## Summary

`npu` provides the opt-in NPU adapter prototype: a reference `AdapterProvider` for the accelerator adapter registry. It declares NPU device capabilities (FP16, Int8, Int4, TensorCore, MatrixMultiply, Convolution, QuantizedInt8, QuantizedInt4, NeuralNetwork, VisionAcceleration, AudioAcceleration) and returns static reference descriptors for `npu:0` and `npu:1` without probing hardware or loading a vendor SDK.

## Usage

```go
package main

import (
	"context"

	"github.com/adhitiad/gotorch/src/accelerator"
	"github.com/adhitiad/gotorch/src/npu"
	"github.com/adhitiad/gotorch/src/platform"
)

func main() {
	// Register the NPU adapter explicitly
	registry := &accelerator.AdapterRegistry{}
	if err := registry.Register(npu.NPURegistration()); err != nil {
		panic(err)
	}

	// Discover NPU devices with opt-in build tag
	opts := accelerator.AdapterDiscoveryOptions{
		Runtime:               platform.Current(),
		AllowedAdapterBuildTags: []accelerator.AdapterBuildTag{accelerator.AdapterBuildTag("gotorch_npu")},
	}
	result, err := registry.Discover(context.Background(), opts)
	if err != nil {
		panic(err)
	}
	_ = result
}
```

## Contracts

- Requires `gotorch_npu` build tag; without it `NewNPUAdapter()` returns `nil`.
- `Discover` never fails due to missing SDK — returns empty slice instead.
- Device descriptors declare capabilities: FP16, Int8, Int4, TensorCore, MatrixMultiply, Convolution, QuantizedInt8, QuantizedInt4, NeuralNetwork, VisionAcceleration, AudioAcceleration.
- Reference runtime/driver versions: `npu-v1` / `ref-1.0`.

## Limitations

- The package does not execute NPU kernels, probe hardware, or load a vendor runtime.
- It is a reference prototype for testing adapter contract integration.
- BF16 and mixed precision are not declared in this prototype.

## See also

- [`accelerator` package](../accelerator.md)
- [NPU adapter guide](../../guides/NPU_ADAPTER.md)