# `machine` package

> Status: `Implemented` · Import: `github.com/adhitiad/gotorch/src/machine`

## Summary

`machine` implements the mandatory compute machine gate. It rejects unsupported targets, untrusted CPU feature snapshots and missing Pure Go reference backends.

## Usage

```go
package main

import (
	"github.com/adhitiad/gotorch/src/machine"
)

func main() {
	if err := machine.Check(); err != nil {
		panic(err)
	}
}
```

## Contracts

- `machine.Inspect` returns the machine snapshot without enforcing the gate.
- `machine.Check` enforces the gate and wraps failures in documented sentinels.

## Limitations

- The gate does not probe accelerator hardware; accelerator specific checks live in their own packages.

## See also

- [`gpu` package](gpu.md)
- [Optional GPU backend guide](../../guides/GPU_BACKEND.md)
