# TPU Adapter Guide

> Status: Experimental · Import: `github.com/adhitiad/gotorch/src/tpu`

This guide describes the opt-in TPU adapter prototype provided by the `tpu` package.

## Overview

The TPU adapter follows the vendor-neutral `accelerator.AdapterProvider` contract. It is an opt-in reference implementation that:

- Declares TPU device capabilities (FP16, BF16, Int8, MatrixMultiply, SparseMatMul, EmbeddingLookup, DynamicShapes)
- Returns static reference descriptors for `tpu:0` and `tpu:1` without probing hardware
- Does not require a TPU SDK or runtime to be present
- Returns an empty slice (not an error) when the TPU SDK is absent

## Build Tag

The adapter is only available when compiled with the `gotorch_tpu` build tag:

```bash
go build -tags gotorch_tpu ./...
go test -tags gotorch_tpu ./src/tpu
```

Without the build tag, `tpu.NewTPUAdapter()` returns `nil` and `TPURegistration()` returns an empty struct.

## Registration

Register the adapter explicitly with the `AdapterRegistry`:

```go
import (
	"github.com/adhitiad/gotorch/src/accelerator"
	"github.com/adhitiad/gotorch/src/tpu"
)

registry := accelerator.NewAdapterRegistry()
if err := registry.Register(tpu.TPURegistration()); err != nil {
	// handle error
}
```

## Discovery

Discover TPU devices with explicit runtime and build-tag allowlist:

```go
import (
	"context"
	"github.com/adhitiad/gotorch/src/accelerator"
	"github.com/adhitiad/gotorch/src/platform"
)

opts := accelerator.AdapterDiscoveryOptions{
	Runtime:                platform.Current(),
	AllowedAdapterBuildTags: []accelerator.AdapterBuildTag{accelerator.AdapterBuildTag("gotorch_tpu")},
}
result, err := registry.Discover(context.Background(), opts)
```

## Declared Capabilities

| Capability | Description |
|------------|-------------|
| FP16 | Half-precision floating point |
| BF16 | BFloat16 floating point |
| Int8 | 8-bit integer |
| MatrixMultiply | Hardware matrix multiply |
| SparseMatMul | Sparse matrix multiplication |
| EmbeddingLookup | Embedding table lookup |
| DynamicShapes | Dynamic tensor shapes |

## Reference Devices

| Device ID | Runtime Version | Driver Version | Max Batch | Max Memory |
|-----------|----------------|----------------|-----------|------------|
| tpu:0 | tpu-v2 | ref-1.0 | 256 | 16 GiB |
| tpu:1 | tpu-v2 | ref-1.0 | 128 | 8 GiB |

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
- Mixed precision (Int4) and quantized dtypes not declared
- Returns empty slice when TPU SDK absent (not an error)

## See Also

- [`accelerator` package](../usage/accelerator.md)
- [`tpu` package](../usage/tpu.md)
- [TPU support matrix](./TPU_SUPPORT_MATRIX.md)
- [Accelerator parity and benchmark evidence](./ACCELERATOR_EVIDENCE.md)
- [Platform support](../guides/PLATFORMS.md)