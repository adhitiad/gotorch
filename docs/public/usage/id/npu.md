# Paket `npu`

> Status: `Experimental` · Impor: `github.com/adhitiad/gotorch/src/npu`

## Ringkasan

Paket `npu` menyediakan prototipe adapter NPU yang dapat diminta: referensi `AdapterProvider` untuk registry adapter akselerator. Paket ini mendeklarasikan kemampuan perangkat NPU (FP16, Int8, Int4, TensorCore, MatrixMultiply, Convolution, QuantizedInt8, QuantizedInt4, NeuralNetwork, VisionAcceleration, AudioAcceleration) dan mengembalikan deskriptor referensi statis untuk `npu:0` dan `npu:1` tanpa memindai hardware atau memuat SDK vendor.

## Pemakaian

```go
package main

import (
	"context"

	"github.com/adhitiad/gotorch/src/accelerator"
	"github.com/adhitiad/gotorch/src/npu"
	"github.com/adhitiad/gotorch/src/platform"
)

func main() {
	// Daftarkan adapter NPU secara eksplisit
	registry := &accelerator.AdapterRegistry{}
	if err := registry.Register(npu.NPURegistration()); err != nil {
		panic(err)
	}

	// Temukan perangkat NPU dengan tag build opt-in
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

## Kontrak

- Memerlukan tag build `gotorch_npu`; tanpa itu `NewNPUAdapter()` mengembalikan `nil`.
- `Discover` tidak pernah gagal karena SDK tidak ada — mengembalikan slice kosong.
- Deskriptor perangkat mendeklarasikan capability: FP16, Int8, Int4, TensorCore, MatrixMultiply, Convolution, QuantizedInt8, QuantizedInt4, NeuralNetwork, VisionAcceleration, AudioAcceleration.
- Versi runtime/driver referensi: `npu-v1` / `ref-1.0`.

## Batasan

- Paket ini tidak menjalankan kernel NPU, memindai hardware, atau memuat runtime vendor.
- Merupakan prototipe referensi untuk pengujian integrasi kontrak adapter.
- BF16 dan presisi campur tidak dideklarasikan di prototipe ini.

## Lihat juga

- [Paket `accelerator`](../accelerator.md)
- [Panduan adapter NPU](../../guides/NPU_ADAPTER.md)