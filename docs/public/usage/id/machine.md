# Paket `machine`

> Status: `Implemented` · Import: `github.com/adhitiad/gotorch/src/machine`

## Ringkasan

Paket `machine` implementasikan gerbang mesin komputasi yang wajib. Paket ini menolak target yang tidak didukung, snapshot fitur CPU yang tidak dapat dipercaya, dan backend referensi Pure Go yang hilang.

## Pemakaian

```go
package main

import (
	"github.com/adhitiad/gotorch/src/machine"
)

func main() {
	if err := machine.Check(); err != nil {
		panic(err)
	}
}
```

## Kontrak

- `machine.Inspect` mengembalikan snapshot mesin tanpa menjalankan gerbang.
- `machine.Check` menjalankan gerbang dan membalikkan kegagalan ke sentinel yang telah didokumentasikan.

## Batasan

- Gerbang tidak memindai hardware akselerator; pemeriksaan khusus akselerator berada di paket masing-masing.

## Lihat juga

- [Paket `gpu`](gpu.md)
- [Panduan backend GPU](../../guides/GPU_BACKEND.md)
