# Paket `tpu`

> Status: `Experimental` · Impor: `github.com/adhitiad/gotorch/src/tpu`

## Ringkasan

Paket `tpu` menyediakan prototipe adapter TPU yang dapat diminta: referensi `AdapterProvider` untuk registry adapter akselerator. Paket ini mendeklarasikan kemampuan perangkat TPU (FP16, BF16, Int8, MatrixMultiply, SparseMatMul, EmbeddingLookup, DynamicShapes) dan mengembalikan deskriptor referensi statis untuk `tpu:0` dan `tpu:1` tanpa memindai hardware atau memuat SDK vendor.

## Pemakaian

```go
package main

import (
	"context"

	"github.com/adhitiad/gotorch/src/accelerator"
	"github.com/adhitiad/gotorch/src/tpu"
	"github.com/adhitiad/gotorch/src/platform"
)

func main() {
	// Daftarkan adapter TPU secara eksplisit
	registry := &accelerator.AdapterRegistry{}
	if err := registry.Register(tpu.TPURegistration()); err != nil {
		panic(err)
	}

	// Temukan perangkat TPU dengan tag build opt-in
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

## Kontrak

- Memerlukan tag build `gotorch_tpu`; tanpa itu `NewTPUAdapter()` mengembalikan `nil`.
- `Discover` tidak pernah gagal karena SDK tidak ada — mengembalikan slice kosong.
- Deskriptor perangkat mendeklarasikan capability: FP16, BF16, Int8, MatrixMultiply, SparseMatMul, EmbeddingLookup, DynamicShapes.
- Versi runtime/driver referensi: `tpu-v2` / `ref-1.0`.

## Batasan

- Paket ini tidak menjalankan kernel TPU, memindai hardware, atau memuat runtime vendor.
- Merupakan prototipe referensi untuk pengujian integrasi kontrak adapter.
- Presisi campur dan dtype terkuantisasi (Int4) tidak dideklarasikan di prototipe ini.

## Lihat juga

- [Paket `accelerator`](../accelerator.md)
- [Panduan adapter TPU](../../guides/TPU_ADAPTER.md)