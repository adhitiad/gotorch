# Paket `errs`

> Status: `Implemented` · Import: `github.com/adhitiad/gotorch/src/errs` · Fase: P0

## Ringkasan

`errs` berisi sentinel error bersama untuk seluruh framework. Paket lain membungkus sentinel ini dengan `fmt.Errorf("%w: ...", err)` sehingga pemanggil dapat memakai `errors.Is`.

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
	_, err := shape.New(-1, 2)
	if errors.Is(err, errs.ErrInvalidShape) {
		fmt.Println("bentuk ditolak:", err)
	}

	err = fmt.Errorf("membaca checkpoint: %w", errs.ErrInvalidState)
	fmt.Println(errors.Is(err, errs.ErrInvalidState)) // true
}
```

## Kontrak

- Gunakan `errors.Is` untuk sentinel, jangan membandingkan pesan string.
- Error umum: `ErrInvalidArgument`, `ErrInvalidShape`, `ErrShapeOverflow`, `ErrUnsupportedDType`, `ErrInvalidLayout`, `ErrOutOfBounds`, `ErrStorageReleased`, `ErrInvalidState`.
- Error khusus lapisan: `ErrOverlappingWrite` (tensor), `ErrNoGradient` dan `ErrGradientShapeMismatch` (autograd), `ErrGraphCycle`, `ErrNodeNotFound`, `ErrValueNotFound`, `ErrInvalidGraph` (compiler).
- Error distribusi dan backend: `ErrInvalidDistributedID`, `ErrUnsupportedOperation`, `ErrUnsupportedBackend`, `ErrInvalidSerialization`, `ErrUnsupportedSerializationVersion`, `ErrOperationAlreadyRegistered`, `ErrDuplicateNodeID`, `ErrDuplicateValueID`.
- Jangan memicu panic untuk input pengguna yang invalid; kembalikan error yang membungkus sentinel yang tepat.

## Batasan

- `errs` tidak mendefinisikan tipe error kustom dengan data tambahan. Untuk batas sumber daya, paket `distributed` dan `interop` memiliki `ResourceLimitError` sendiri.

## Lihat juga

- [Paket `shape`](shape.md)
- [Pedoman error](../../CORE_CONTRACTS.md)
