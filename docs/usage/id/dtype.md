# Paket `dtype`

> Status: `Implemented` · Import: `github.com/adhitiad/gotorch/src/dtype` · Fase: P0

## Ringkasan

`dtype.DType` adalah identitas representasi elemen tensor: `Invalid`, `Bool`, `Int8`–`Int64`, `Uint8`–`Uint64`, `Float16`, `BFloat16`, `Float32`, `Float64`, `Complex64`, `Complex128`. Paket ini hanya berisi metadata tipe; konversi nilai berada di `src/tensor` dan `src/quantization`.

## Pemakaian

```go
package main

import (
	"errors"
	"fmt"

	"github.com/adhitiad/gotorch/src/dtype"
	"github.com/adhitiad/gotorch/src/errs"
)

func main() {
	d := dtype.Float32
	fmt.Println(d, d.Valid(), d.IsFloat(), d.IsNumeric())

	size, err := d.Size() // 4 byte
	if err != nil {
		panic(err)
	}
	fmt.Println(size)

	if _, err := dtype.Invalid.Size(); !errors.Is(err, errs.ErrUnsupportedDType) {
		fmt.Println("unexpected error:", err)
	}
}
```

## Kontrak

- `Valid()` bernilai false hanya untuk `dtype.Invalid`; nilai di luar daftar juga dianggap tidak valid.
- `Size()` mengembalikan lebar byte tetap per elemen dan error `errs.ErrUnsupportedDType` untuk dtype tanpa ukuran yang didukung.
- Klasifikasi `IsFloat`, `IsInteger`, `IsComplex`, `IsNumeric` murni berdasarkan identitas dtype, bukan nilai tensor.
- `Float16Bits` dan `BFloat16Bits` adalah payload 16-bit mentah di `src/tensor`; keduanya bukan `dtype.Float16`/`BFloat16` yang dapat dihitung langsung.

## Batasan

- Tidak ada promosi atau konversi otomatis antar dtype. Operasi yang tidak mendukung suatu dtype harus menolaknya dengan `errs.ErrUnsupportedDType`.
- Daftar dtype bersifat stabil untuk P0, tetapi API masih pre-1.0.

## Lihat juga

- [Paket `tensor`](tensor.md)
- [Paket `errs`](errs.md)
- [Kontrak inti](../../CORE_CONTRACTS.md)
