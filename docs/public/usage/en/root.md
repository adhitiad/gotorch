# Root package `gotorch`

> Status: `Implemented` · Import: `github.com/adhitiad/gotorch`

## Summary

The package at the module root contains only the `Version` constant. The entire framework implementation lives under `github.com/adhitiad/gotorch/src/...`. This facade is retained so old imports keep working.

## Usage

```go
package main

import (
	"fmt"

	gotorch "github.com/adhitiad/gotorch"
)

func main() {
	fmt.Println(gotorch.Version) // 0.2.5
}
```

## Contracts

- `Version` is the source version of the current commit; API compatibility follows the [API stability policy](../../guides/API_STABILITY.md).
- Do not add tensor implementations, kernels, or application wiring to the root package. Add new packages under `src/<name>/`.
- To use framework capabilities, import the relevant `src/` package, for example `src/tensor`.

## Limitations

- There are no tensor operations, autograd, or model I/O in the facade.
- The version constant does not read `go.mod` or build metadata at runtime.

## See also

- [Package index](README.md)
- [`gotorch.go`](../../../../gotorch.go)
- [Repository layout](../../README.md)
