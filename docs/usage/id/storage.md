# Paket `storage`

> Status: `Implemented` · Import: `github.com/adhitiad/gotorch/src/storage` · Fase: P0/P1

## Ringkasan

`storage.Storage` adalah satu handle yang dapat dilepas-lepaskan secara independen atas sebuah alokasi byte bersama. `HeapAllocator` adalah alokator CPU berbasis heap Go yang dipakai oleh `tensor`.

## Pemakaian

```go
package main

import (
	"context"
	"errors"
	"fmt"

	"github.com/adhitiad/gotorch/src/errs"
	"github.com/adhitiad/gotorch/src/storage"
)

func main() {
	ctx := context.Background()
	allocator := storage.NewHeapAllocator()

	handle, err := allocator.Allocate(ctx, 8)
	if err != nil {
		panic(err)
	}
	defer handle.Release()

	if _, err := handle.WriteAt([]byte{1, 2, 3, 4}, 0); err != nil {
		panic(err)
	}
	buf := make([]byte, 4)
	if _, err := handle.ReadAt(buf, 0); err != nil {
		panic(err)
	}
	fmt.Println(buf, handle.Size())

	fmt.Println(storage.ValidateRange(8, 6, 4) != nil) // true: melewati batas

	retained, err := handle.Retain()
	if err != nil {
		panic(err)
	}
	defer retained.Release()
	if err := handle.Release(); err == nil {
		fmt.Println("handle pertama dilepaskan")
	}
	if err := handle.Release(); !errors.Is(err, errs.ErrStorageReleased) {
		fmt.Println("unexpected error:", err)
	}
}
```

## Kontrak

- `Retain()` mengembalikan handle baru yang dilepaskan terpisah; `Release()` hanya melepaskan handle pemanggil.
- `Release()` kedua kali pada handle yang sama mengembalikan `errs.ErrStorageReleased`.
- `ReadAt`/`WriteAt` mengikuti semantik `io.ReaderAt`/`io.WriterAt` dan menolak pemakaian setelah `Release`.
- `ValidateRange(size, offset, length)` memeriksa rentang byte dengan aman terhadap overflow.
- Bacaan bersamaan aman. Penulisan harus dikoordinasikan pemanggil agar rentang byte tidak saling overlap.

## Batasan

- `HeapAllocator` mengalokasikan memori proses; tidak ada alokator NUMA, file-backed, atau jaringan di paket ini.
- `Allocator` hanya menerima `context.Context` dan ukuran byte; tidak ada opsi alignment publik.

## Lihat juga

- [Paket `memory`](memory.md)
- [Paket `tensor`](tensor.md)
- [Model memori](../../MEMORY_MODEL.md)
