# `tensor` package

> Status: `Implemented` · Import: `github.com/adhitiad/gotorch/src/tensor`

## Summary

`Tensor` is a CPU value with dtype, shape, strides, layout, and a shared-ownership storage handle. Typed constructors (`From`, `Read`, `At`, `Set`, `Write`) use the generic Go type `Element`; `NewTensor` uses a runtime `dtype.DType`.

## Usage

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

## Contracts

- `Close` releases one handle; `Retain` creates an independent handle. `Copy` and `Contiguous` produce new tensors with their own storage.
- `ReplaceStorage` swaps the backing storage in place (same tensor pointer, validated size, old storage released after the new one is retained); it is a mutation and must not race with concurrent reads.
- `Slice`, `Narrow`, `Select`, `Reshape`, `Transpose`, and `BroadcastTo` are views that keep holding the underlying storage. Close views when finished.
- Overlapping views must not be bulk-written; `Write` returns `errs.ErrOverlappingWrite`.
- `Reshape` requires contiguous input and does not support negative strides.
- `MarshalBinary`/`UnmarshalBinary` use a versioned pre-1.0 binary format, not a permanent checkpoint format.

## Limitations

- There is no tensor arithmetic in this package yet; `Add`/`Mul`/`Sum` live in `src/autograd` and general kernels in `src/compute`.
- `Float16Bits` and `BFloat16Bits` are read as raw payloads, not automatically converted float values.

## See also

- [Tensor API](../../api/TENSOR_API.md)
- [`shape` package](shape.md) · [`storage` package](storage.md)
- [`autograd` package](autograd.md)
