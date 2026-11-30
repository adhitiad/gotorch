# Root package `gotorch`

> Status: `Implemented` · Import: `github.com/adhitiad/gotorch` · Phase: P0 (facade)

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
	fmt.Println(gotorch.Version) // 0.1.0-alpha.1
}
```

## Contracts

- `Version` is the source version of the commit in use, not an API compatibility guarantee. The project is still pre-1.0.
- Do not add tensor implementations, kernels, or application wiring to the root package. Add new packages under `src/<name>/`.
- To use framework capabilities, import the relevant `src/` package, for example `src/tensor`.

## Limitations

- There are no tensor operations, autograd, or model I/O in the facade.
- The version constant does not read `go.mod` or build metadata at runtime.

## See also

- [Package index](README.md)
- [`gotorch.go`](../../../gotorch.go)
- [Repository layout](../../TASK.md#2-repository-layout-and-source-code-placement)
