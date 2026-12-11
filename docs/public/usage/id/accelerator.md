# Paket `accelerator`

> Status: `Experimental` · Import: `github.com/adhitiad/gotorch/src/accelerator`

## Ringkasan

Paket `accelerator` mendefinisikan kontrak backend akselerator: perangkat, capability, backend, coverage, penempatan, sumber daya, seleksi, dan receipt perpindahan. Paket ini menjadi batas yang dipakai oleh backend GPU yang dapat diminta.

## Pemakaian

```go
package main

import (
	"context"

	"github.com/adhitiad/gotorch/src/accelerator"
	"github.com/adhitiad/gotorch/src/gpu"
)

func main() {
	config := gpu.DefaultConfig()
	config.Enabled = true
	config.Device = accelerator.Device{Kind: accelerator.DeviceKindGPU, ID: "cuda:0"}
	config.Capabilities = accelerator.Capabilities(accelerator.CapabilityFP16)

	discovery, err := gpu.Discover(context.Background(), config)
	if err != nil {
		panic(err)
	}
	_ = discovery
}
```

## Kontrak

- Identitas perangkat, kebutuhan capability, dan registrasi backend bersifat eksplisit.
- Permintaan dan receipt perpindahan divalidasi sebelum eksekusi.
- Entri coverage memisahkan status tidak didukung, referensi, eksperimental, dan terverifikasi paritas.

## Batasan

- Paket ini mendefinisikan kontrak dan metadata; eksekusi konkrit memerlukan implementasi backend akselerator.

## Lihat juga

- [Paket `gpu`](gpu.md)
- [Panduan backend GPU](../../guides/GPU_BACKEND.md)
