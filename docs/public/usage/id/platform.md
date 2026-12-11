# Paket `platform`

> Status: `Implemented` · Import: `github.com/adhitiad/gotorch/src/platform`

## Ringkasan

`platform.Target` memetakan pasangan OS/arsitektur ke `SupportLevel`. Paket ini dipakai untuk keputusan kompatibilitas statis, bukan deteksi kemampuan SIMD runtime.

## Pemakaian

```go
package main

import (
	"fmt"

	"github.com/adhitiad/gotorch/src/platform"
)

func main() {
	target := platform.Current()
	fmt.Println(target.OS, target.Arch, target.SupportLevel(), target.Supported)

	custom := platform.Target{OS: "linux", Arch: "arm64"}
	fmt.Println(custom.Supported, custom.SupportLevel())
}
```

## Kontrak

- Platform utama: Windows AMD64. Platform kompatibilitas: Linux AMD64 dan Linux ARM64.
- `SupportLevel` menjelaskan komitmen validasi CI, bukan jaminan bahwa semua fitur tersedia di semua target.
- `Supported` bernilai true untuk target dalam matriks yang divalidasi.
- Deteksi fitur CPU saat runtime berada di `compute.DetectCPUFeatures`.

## Batasan

- Tidak ada dukungan GPU/CUDA/DirectML/CGo di kontrak platform inti. GPU, TPU, dan NPU belum menjadi backend eksekusi; `src/device` hanya melaporkan informasi GPU secara pasif. Dukungan akselerator opsional bersifat eksperimental dan belum diimplementasikan di platform inti.
- `Current` membaca `runtime.GOOS`/`runtime.GOARCH`; tidak memeriksa versi OS atau mikroarsitektur.

## Lihat juga

- [Matriks platform](../../guides/PLATFORMS.md)
- [Paket `compute`](compute.md)
