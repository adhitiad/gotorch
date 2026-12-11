# Paket `storage`

> Status: `Implemented` · Import: `github.com/adhitiad/gotorch/src/storage`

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
	fmt.Println(buf, handle.Size)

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

- `Retain` mengembalikan handle baru yang dilepaskan terpisah; `Release` hanya melepaskan handle pemanggil.
- `Release` kedua kali pada handle yang sama mengembalikan `errs.ErrStorageReleased`.
- `ReadAt`/`WriteAt` mengikuti semantik `io.ReaderAt`/`io.WriterAt` dan menolak pemakaian setelah `Release`.
- `ValidateRange(size, offset, length)` memeriksa rentang byte dengan aman terhadap overflow.
- Bacaan bersamaan aman. Penulisan harus dikoordinasikan pemanggil agar rentang byte tidak saling overlap.

## Storage read-only ter-map/file-backed

- `MmapReadOnly(path)` / `MmapReadOnlyRegion(path, offset, length)` memetakan file read-only menjadi storage. `Retain` mengembalikan handle independen; final unmap/close terjadi saat handle terakhir dilepas.
- `OpenFileReadOnly(path)` membuka handle storage `ReadAt` read-only yang terbatas. `OpenReadOnly`/`OpenReadOnlyStorage` mencoba mmap lebih dulu lalu fallback ke `ReadAt` file.
- `BoundedReaderAt` mengekspos window `[Offset, Length)` yang sudah diperiksa di atas `io.ReaderAt`.
- `Residency` memegang handle storage immutable dan `Acquire()` mengembalikan handle storage independen untuk sesi/pengguna.
- `Stats()` melaporkan `open_mappings`, `mapped_bytes` (byte virtual ter-map), dan `outstanding_handles` global per proses. `ResidentBytes()` bersifat best-effort/spesifik platform.
- Storage lazy (`NewLazyStorage`/`LazyAllocator`) mematerialisasi seluruh isinya pada `ReadAt` pertama (tepat sekali, error ter-cache) dan bersifat read-only; `LazyMaterialized` melaporkan apakah materialisasi sudah terjadi tanpa memicunya. Handle lazy tidak dihitung di `Stats()`.

## Batasan

- `HeapAllocator` mengalokasikan memori proses; tidak ada alokator NUMA atau jaringan di paket ini.
- Storage ter-map bersifat read-only dan opsional. Byte ter-map adalah byte virtual/address-space, bukan bukti RAM resident.
- `MmapReadOnly` memetakan satu file penuh; untuk window besar gunakan `MmapReadOnlyRegion` atau `BoundedReaderAt`.
- `ResidentBytes()` dapat mengembalikan `ErrUnsupportedBackend` pada platform yang belum mengimplementasikan pelaporan RSS.
- `Allocator` hanya menerima `context.Context` dan ukuran byte; tidak ada opsi alignment publik.

## Lihat juga

- [Paket `memory`](memory.md)
- [Paket `tensor`](tensor.md)
- [Model memori](../../guides/MEMORY_MODEL.md)
