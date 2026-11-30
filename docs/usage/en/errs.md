# `errs` package

> Status: `Implemented` · Import: `github.com/adhitiad/gotorch/src/errs` · Phase: P0

## Summary

`errs` contains shared sentinel errors for the whole framework. Other packages wrap these sentinels with `fmt.Errorf("%w: ...", err)` so callers can use `errors.Is`.

## Usage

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

## Contracts

- Use `errors.Is` for sentinels; do not compare string messages.
- Common errors: `ErrInvalidArgument`, `ErrInvalidShape`, `ErrShapeOverflow`, `ErrUnsupportedDType`, `ErrInvalidLayout`, `ErrOutOfBounds`, `ErrStorageReleased`, `ErrInvalidState`.
- Layer-specific errors: `ErrOverlappingWrite` (tensor), `ErrNoGradient` and `ErrGradientShapeMismatch` (autograd), `ErrGraphCycle`, `ErrNodeNotFound`, `ErrValueNotFound`, `ErrInvalidGraph` (compiler).
- Distributed and backend errors: `ErrInvalidDistributedID`, `ErrUnsupportedOperation`, `ErrUnsupportedBackend`, `ErrInvalidSerialization`, `ErrUnsupportedSerializationVersion`, `ErrOperationAlreadyRegistered`, `ErrDuplicateNodeID`, `ErrDuplicateValueID`.
- Do not panic on invalid user input; return an error wrapping the appropriate sentinel.

## Limitations

- `errs` does not define custom error types with extra data. For resource limits, the `distributed` and `interop` packages have their own `ResourceLimitError`.

## See also

- [`shape` package](shape.md)
- [Error guidelines](../../CORE_CONTRACTS.md)
