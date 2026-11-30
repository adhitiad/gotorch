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
)

func main {
	config := gpu.DefaultConfig()
	config.Enabled = true
	config.Device = accelerator.Device{Kind: accelerator.DeviceKindGPU, ID: "cuda:0"}

	discovery, err := gpu.Discover(context.Background(), config)
	if err != nil {
		return err
	}

	transferer, err := gpu.NewTransferer(context.Background(), config)
	if err != nil {
		return err
	}

	buffer, receipt, err := transferer.ToDevice(context.Background(), source)
	if err != nil {
		return err
	}
	defer buffer.Close()
	_, err = transferer.ToHost(context.Background(), buffer)
	if err != nil {
		return err
	}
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
