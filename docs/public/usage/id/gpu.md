# Paket `gpu`

> Status: `Experimental` · Import: `github.com/adhitiad/gotorch/src/gpu`

## Ringkasan

Paket `gpu` menyediakan jalur referensi untuk backend GPU yang dapat diminta: penemuan perangkat secara eksplisit, pemilihan perangkat secara eksplisit, dan perpindahan tensor yang dibatasi antara host dan device. Paket ini tidak memindai hardware, memuat runtime vendor, mengalokasikan memori device, atau menjalankan kernel.

## Pemakaian

```go
package main

import (
	"context"

	"github.com/adhitiad/gotorch/src/accelerator"
	"github.com/adhitiad/gotorch/src/gpu"
	"github.com/adhitiad/gotorch/src/tensor"
)

func main() {
	config := gpu.DefaultConfig()
	config.Enabled = true
	config.Device = accelerator.Device{Kind: accelerator.DeviceKindGPU, ID: "cuda:0"}

	discovery, err := gpu.Discover(context.Background(), config)
	if err != nil {
		panic(err)
	}
	_ = discovery

	source, err := tensor.From([]float32{1, 2, 3, 4}, 2, 2)
	if err != nil {
		panic(err)
	}
	defer source.Close()

	transferer, err := gpu.NewTransferer(context.Background(), config)
	if err != nil {
		panic(err)
	}

	buffer, receipt, err := transferer.ToDevice(context.Background(), source)
	if err != nil {
		panic(err)
	}
	defer buffer.Close()
	host, _, err := transferer.ToHost(context.Background(), buffer)
	if err != nil {
		panic(err)
	}
	defer host.Close()
	_ = receipt
}
```

## Kontrak

- Penemuan memerlukan tag build `gotorch_gpu` dan konfigurasi yang diaktifkan.
- Pemilihan bersifat eksplisit dan tidak jatuh ke device lain.
- Perpindahan dibatasi oleh batas sumber daya, batas waktu, dan kebijakan fallback eksplisit.

## Batasan

- Paket ini belum menjalankan kernel GPU, mengklaim dukungan capability, atau memberikan bukti paritas.
- Kebijakan presisi campur dan toleransi didefinisikan lewat `gpu.PrecisionPolicy`; dtype kompute yang tidak didukung gagal secara eksplisit.

## Lihat juga

- [Paket `accelerator`](accelerator.md)
- [Panduan backend GPU](../../guides/GPU_BACKEND.md)
