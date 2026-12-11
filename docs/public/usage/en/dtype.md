# `dtype` package

> Status: `Implemented` · Import: `github.com/adhitiad/gotorch/src/dtype`

## Summary

`dtype.DType` is the identity of a tensor element representation: `Invalid`, `Bool`, `Int8`–`Int64`, `Uint8`–`Uint64`, `Float16`, `BFloat16`, `Float32`, `Float64`, `Complex64`, `Complex128`. This package contains type metadata only; value conversion lives in `src/tensor` and `src/quantization`.

## Usage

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

## Contracts

- `Valid` is false only for `dtype.Invalid`; values outside the list are also considered invalid.
- `Size` returns a fixed byte width per element and `errs.ErrUnsupportedDType` for dtypes without a supported size.
- `IsFloat`, `IsInteger`, `IsComplex`, and `IsNumeric` classify purely by dtype identity, not tensor values.
- `Float16Bits` and `BFloat16Bits` are raw 16-bit payloads in `src/tensor`; they are not directly computable `dtype.Float16`/`BFloat16` values.

## Limitations

- There is no automatic promotion or conversion between dtypes. Operations that do not support a dtype must reject it with `errs.ErrUnsupportedDType`.
- The dtype list is stable for the foundation, but the API is still pre-1.0.

## See also

- [`tensor` package](tensor.md)
- [`errs` package](errs.md)
- [Core contracts](../../guides/CORE_CONTRACTS.md)
