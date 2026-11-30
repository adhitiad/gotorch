# `storage` package

> Status: `Implemented` · Import: `github.com/adhitiad/gotorch/src/storage` · Phase: P0/P1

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

## Contracts

- `Retain()` returns a new handle released separately; `Release()` releases only the caller's handle.
- A second `Release()` on the same handle returns `errs.ErrStorageReleased`.
- `ReadAt`/`WriteAt` follow `io.ReaderAt`/`io.WriterAt` semantics and reject use after `Release`.
- `ValidateRange(size, offset, length)` checks a byte range safely against overflow.
- Concurrent reads are safe. Writes must be coordinated by the caller so byte ranges do not overlap.

## Limitations

- `HeapAllocator` allocates process memory; there are no NUMA, file-backed, or network allocators in this package.
- `Allocator` accepts only `context.Context` and a byte size; there are no public alignment options.

## See also

- [`memory` package](memory.md)
- [`tensor` package](tensor.md)
- [Memory model](../../MEMORY_MODEL.md)
