# NPU Adapter Guide

> Status: Experimental · Import: `github.com/adhitiad/gotorch/src/npu`

This guide describes the opt-in NPU adapter prototype provided by the `npu` package.

## Overview

The NPU adapter follows the vendor-neutral `accelerator.AdapterProvider` contract. It is an opt-in reference implementation that:

- Declares NPU device capabilities (FP16, Int8, Int4, TensorCore, MatrixMultiply, Convolution, QuantizedInt8, QuantizedInt4, NeuralNetwork, VisionAcceleration, AudioAcceleration)
- Returns static reference descriptors for `npu:0` and `npu:1` without probing hardware
- Does not require an NPU SDK or runtime to be present
- Returns an empty slice (not an error) when the NPU SDK is absent

## Build Tag

The adapter is only available when compiled with the `gotorch_npu` build tag:

```bash
go build -tags gotorch_npu ./...
go test -tags gotorch_npu ./src/npu
```

Without the build tag, `npu.NewNPUAdapter()` returns `nil` and `NPURegistration()` returns an empty struct.

## Registration

Register the adapter explicitly with the `AdapterRegistry`:

```go
import (
	"github.com/adhitiad/gotorch/src/accelerator"
	"github.com/adhitiad/gotorch/src/npu"
)

registry := accelerator.NewAdapterRegistry()
if err := registry.Register(npu.NPURegistration()); err != nil {
	// handle error
}
```

## Discovery

Discover NPU devices with explicit runtime and build-tag allowlist:

```go
import (
	"context"
	"github.com/adhitiad/gotorch/src/accelerator"
	"github.com/adhitiad/gotorch/src/platform"
)

opts := accelerator.AdapterDiscoveryOptions{
	Runtime:                platform.Current(),
	AllowedAdapterBuildTags: []accelerator.AdapterBuildTag{accelerator.AdapterBuildTag("gotorch_npu")},
}
result, err := registry.Discover(context.Background(), opts)
```

## Declared Capabilities

| Capability | Description |
|------------|-------------|
| FP16 | Half-precision floating point |
| Int8 | 8-bit integer |
| Int4 | 4-bit integer |
| TensorCore | Tensor core acceleration |
| MatrixMultiply | Hardware matrix multiply |
| Convolution | Hardware convolution |
| QuantizedInt8 | Quantized int8 operations |
| QuantizedInt4 | Quantized int4 operations |
| NeuralNetwork | Neural network inference |
| VisionAcceleration | Computer vision acceleration |
| AudioAcceleration | Audio processing acceleration |

## Reference Devices

| Device ID | Runtime Version | Driver Version | Max Batch | Max Memory |
|-----------|----------------|----------------|-----------|------------|
| npu:0 | npu-v1 | ref-1.0 | 512 | 8 GiB |
| npu:1 | npu-v1 | ref-1.0 | 256 | 4 GiB |

## Dukungan perangkat fisik (saat ini)

| Aspek | Status |
|---|---|
| Perangkat fisik tervalidasi | Belum ada. |
| Runtime/vendor SDK | Belum terintegrasi. |
| Driver | Belum tervalidasi. |
| OS tervalidasi hardware | Belum ada (kontrak referensi: Linux AMD64 target deklaratif). |
| Eksekusi kernel fisik | Belum ada. |

TPU/NPU **tidak boleh ditandai implemented** sebelum eksekusi fisik pada perangkat nyata dibuktikan dengan tes dan bukti.

## Limitations

- No hardware probing, no vendor SDK loading, no kernel execution
- Reference prototype for adapter contract integration testing only
- Mixed precision and BF16 not declared in this prototype
- Returns empty slice when NPU SDK absent (not an error)

## See Also

- [`accelerator` package](../usage/accelerator.md)
- [`npu` package](../usage/npu.md)
- [NPU support matrix](./NPU_SUPPORT_MATRIX.md)
- [Accelerator parity and benchmark evidence](./ACCELERATOR_EVIDENCE.md)
- [Platform support](../guides/PLATFORMS.md)