# Paket root `gotorch`

> Status: `Implemented` · Import: `github.com/adhitiad/gotorch` · Fase: P0 (facade)

## Ringkasan

Paket di akar modul hanya berisi konstanta `Version`. Seluruh implementasi framework berada di bawah `github.com/adhitiad/gotorch/src/...`. Facade ini dipertahankan agar import lama tetap berfungsi.

## Pemakaian

```go
package main

import (
	"fmt"

	gotorch "github.com/adhitiad/gotorch"
)

func main() {
	fmt.Println(gotorch.Version) // 0.1.0-alpha.1
}
```

## Kontrak

- `Version` adalah versi sumber dari commit yang sedang dipakai, bukan jaminan kompatibilitas API. Proyek masih pre-1.0.
- Jangan menambahkan implementasi tensor, kernel atau wiring aplikasi ke paket root. Tambahkan paket baru di `src/<nama>/`.
- Untuk memakai kemampuan framework, impor paket `src/` yang bersangkutan, misalnya `src/tensor`.

## Batasan

- Tidak ada operasi tensor, autograd, atau I/O model di facade.
- Konstanta versi tidak membaca `go.mod` atau metadata build secara runtime.

## Lihat juga

- [Indeks paket](README.md)
- [`gotorch.go`](../../../gotorch.go)
- [Tata letak repositori](../../TASK.md#2-repository-layout-and-source-code-placement)
