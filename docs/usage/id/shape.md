# Paket `shape`

> Status: `Implemented` · Import: `github.com/adhitiad/gotorch/src/shape` · Fase: P0/P1

## Ringkasan

`Shape` menyimpan dimensi non-negatif yang immutable. Nilai zero merepresentasikan skalar (rank 0). Paket ini menyediakan pembuatan bentuk, inspeksi, dan aritmetika jumlah elemen yang aman terhadap overflow.

## Pemakaian

```go
package main

import (
	"errors"
	"fmt"

	"github.com/adhitiad/gotorch/src/errs"
	"github.com/adhitiad/gotorch/src/shape"
)

func main() {
	s, err := shape.New(2, 3)
	if err != nil {
		panic(err)
	}
	numel, err := s.Numel()
	if err != nil {
		panic(err)
	}
	fmt.Println(s.Rank(), numel, s) // 2 6 [2,3]

	dim, err := s.Dimension(1)
	fmt.Println(dim, err) // 3 <nil>

	scalar := shape.Scalar()
	fmt.Println(scalar.Rank(), scalar.Equal(shape.Shape{}))

	_, err = shape.New(-1, 4)
	fmt.Println(errors.Is(err, errs.ErrInvalidShape)) // true
}
```

## Kontrak

- `New` menolak dimensi negatif dengan `errs.ErrInvalidShape`.
- `Numel()` mengalikan dimensi dengan pengecekan overflow dan mengembalikan `errs.ErrShapeOverflow` bila hasilnya tidak terwakili.
- `Dimension(axis)` mengembalikan `errs.ErrOutOfBounds` untuk axis di luar `[0, Rank)`.
- `Dims()` mengembalikan salinan; mengubahnya tidak mengubah `Shape`.
- Skalar (`Rank()==0`) dan bentuk kosong (`satu dimensi bernilai 0`) berbeda: skalar memiliki `Numel()==1`, bentuk dengan dimensi 0 memiliki `Numel()==0`.

## Batasan

- Tidak ada operasi broadcast di paket ini; gunakan `tensor.BroadcastShapes`.
- Tidak ada stride atau layout di `Shape`; keduanya ada di `tensor.Metadata`.

## Lihat juga

- [Paket `tensor`](tensor.md)
- [API Tensor](../../TENSOR_API.md)
