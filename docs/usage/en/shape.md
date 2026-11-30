# `shape` package

> Status: `Implemented` · Import: `github.com/adhitiad/gotorch/src/shape` · Phase: P0/P1

## Summary

`Shape` stores immutable non-negative dimensions. A zero value represents a scalar (rank 0). The package provides shape creation, inspection, and overflow-safe element-count arithmetic.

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

## Contracts

- `New` rejects negative dimensions with `errs.ErrInvalidShape`.
- `Numel()` multiplies dimensions with overflow checks and returns `errs.ErrShapeOverflow` if the result is not representable.
- `Dimension(axis)` returns `errs.ErrOutOfBounds` for an axis outside `[0, Rank)`.
- `Dims()` returns a copy; changing it does not change the `Shape`.
- A scalar (`Rank()==0`) and an empty shape (one dimension with value 0) are different: a scalar has `Numel()==1`, a shape with a 0 dimension has `Numel()==0`.

## Limitations

- There are no broadcast operations in this package; use `tensor.BroadcastShapes`.
- `Shape` carries no strides or layout; those live in `tensor.Metadata`.

## See also

- [`tensor` package](tensor.md)
- [Tensor API](../../TENSOR_API.md)
