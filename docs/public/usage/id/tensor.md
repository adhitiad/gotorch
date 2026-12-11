# Paket `tensor`

> Status: `Implemented` · Import: `github.com/adhitiad/gotorch/src/tensor`

## Ringkasan

`Tensor` adalah nilai CPU dengan dtype, shape, stride, layout, dan handle storage yang dimiliki bersama. Konstruktor typed (`From`, `Read`, `At`, `Set`, `Write`) memakai tipe Go generik `Element`; `NewTensor` memakai `dtype.DType` saat runtime.

## Pemakaian

```go
package main

import (
	"fmt"

	"github.com/adhitiad/gotorch/src/tensor"
)

func main() {
	t, err := tensor.From([]float32{1, 2, 3, 4}, 2, 2)
	if err != nil {
 panic(err)
	}
	defer t.Close()

	values, err := tensor.Read[float32](t)
	if err != nil {
 panic(err)
	}
	v, err := tensor.At[float32](t, 1, 0)
	if err != nil {
 panic(err)
	}
	fmt.Println(values, v) // [1 2 3 4] 3

	row, err := t.Slice(0, 1, 2, 1) // view baris kedua
	if err != nil {
 panic(err)
	}
	defer row.Close()

	transposed, err := t.Transpose(0, 1)
	if err != nil {
 panic(err)
	}
	defer transposed.Close()

	metadata, err := t.Metadata()
	if err != nil {
 panic(err)
	}
	fmt.Println(metadata.Shape, metadata.Strides, metadata.IsContiguous())
}
```

## Kontrak

- `Close` melepaskan satu handle; `Retain` membuat handle independen. `Copy` dan `Contiguous` menghasilkan tensor baru dengan storage sendiri.
- `ReplaceStorage` menukar backing storage di tempat (pointer tensor sama, ukuran tervalidasi, storage lama dilepas setelah yang baru di-retain); ini mutasi dan tidak boleh berpacu dengan pembacaan konkuren.
- `Slice`, `Narrow`, `Select`, `Reshape`, `Transpose`, dan `BroadcastTo` adalah view yang tetap menahan storage dasar. Tutup view setelah selesai.
- View yang saling overlap tidak boleh ditulis massal; `Write` mengembalikan `errs.ErrOverlappingWrite`.
- `Reshape` memerlukan input contiguous dan tidak mendukung stride negatif.
- `MarshalBinary`/`UnmarshalBinary` memakai format biner berversi pre-1.0, bukan format checkpoint permanen.

## Batasan

- Belum ada arithmetic tensor di paket ini; `Add`/`Mul`/`Sum` ada di `src/autograd`, kernel umum ada di `src/compute`.
- `Float16Bits` dan `BFloat16Bits` dibaca sebagai payload mentah, bukan nilai float yang dikonversi otomatis.

## Lihat juga

- [API Tensor](../../api/TENSOR_API.md)
- [Paket `shape`](shape.md) · [Paket `storage`](storage.md)
- [Paket `autograd`](autograd.md)
