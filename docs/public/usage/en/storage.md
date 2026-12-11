# `storage` package

> Status: `Implemented` · Import: `github.com/adhitiad/gotorch/src/storage`

## Summary

`storage.Storage` is one independently releasable handle over a shared byte allocation. `HeapAllocator` is a Go-heap-based CPU allocator used by `tensor`.

## Usage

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

## Contracts

- `Retain` returns a new handle released separately; `Release` releases only the caller's handle.
- A second `Release` on the same handle returns `errs.ErrStorageReleased`.
- `ReadAt`/`WriteAt` follow `io.ReaderAt`/`io.WriterAt` semantics and reject use after `Release`.
- `ValidateRange(size, offset, length)` checks a byte range safely against overflow.
- Concurrent reads are safe. Writes must be coordinated by the caller so byte ranges do not overlap.

## Mapped/file-backed read-only storage

- `MmapReadOnly(path)` / `MmapReadOnlyRegion(path, offset, length)` map a read-only file into storage. `Retain` returns an independent handle; final unmap/close happens when the last handle is released.
- `OpenFileReadOnly(path)` opens a bounded read-only `ReadAt` storage handle. `OpenReadOnly`/`OpenReadOnlyStorage` try mmap first and fall back to file `ReadAt`.
- `BoundedReaderAt` exposes a checked `[Offset, Length)` window over an `io.ReaderAt`.
- `Residency` owns an immutable storage handle and `Acquire()` returns independent storage handles for sessions/users.
- `Stats()` reports process-global `open_mappings`, `mapped_bytes` (mapped virtual bytes), and `outstanding_handles`. `ResidentBytes()` is best-effort/platform-specific.
- Lazy storage (`NewLazyStorage`/`LazyAllocator`) materializes its full contents on first `ReadAt` (exactly once, errors cached) and is read-only; `LazyMaterialized` reports whether materialization has happened without triggering it. Lazy handles are not counted in `Stats()`.

## Limitations

- `HeapAllocator` allocates process memory; there are no NUMA or network allocators in this package.
- Mapped storage is read-only and optional. Mapped bytes are virtual/address-space bytes, not proof of resident RAM.
- `MmapReadOnly` maps a whole file; for large windows use `MmapReadOnlyRegion` or `BoundedReaderAt`.
- `ResidentBytes()` may return `ErrUnsupportedBackend` on platforms where RSS reporting is not implemented.
- `Allocator` accepts only `context.Context` and a byte size; there are no public alignment options.

## See also

- [`memory` package](memory.md)
- [`tensor` package](tensor.md)
- [Memory model](../../guides/MEMORY_MODEL.md)
