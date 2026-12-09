# Paket root `gotorch`

> Status: `Implemented` · Import: `github.com/adhitiad/gotorch`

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
	fmt.Println(gotorch.Version) // 0.2.6
}
```

## Kontrak

- `Version` adalah versi sumber dari commit yang sedang dipakai; jaminan kompatibilitas API mengikuti [kebijakan stabilitas API](../../guides/API_STABILITY.md).
- Jangan menambahkan implementasi tensor, kernel atau wiring aplikasi ke paket root. Tambahkan paket baru di `src/<nama>/`.
- Untuk memakai kemampuan framework, impor paket `src/` yang bersangkutan, misalnya `src/tensor`.

## Batasan

- Tidak ada operasi tensor, autograd, atau I/O model di facade.
- Konstanta versi tidak membaca `go.mod` atau metadata build secara runtime.

## Lihat juga

- [Indeks paket](README.md)
- [`gotorch.go`](../../../../gotorch.go)
- [Tata letak repositori](../../README.md)
