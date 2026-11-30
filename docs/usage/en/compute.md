# `compute` package

> Status: `Implemented` · Import: `github.com/adhitiad/gotorch/src/compute` · Phase: P3

## Summary

`compute` defines the kernel contracts and backend registry. The Pure Go reference path is always available; SIMD and OpenBLAS are optional paths selected by `KernelSpec` and `Invocation`.

## Usage

```go
package main

import (
	"fmt"

	"github.com/adhitiad/gotorch/src/compute"
	"github.com/adhitiad/gotorch/src/dtype"
	"github.com/adhitiad/gotorch/src/tensor"
)

func main() {
	registry, err := compute.NewDefaultCPURegistry()
	if err != nil {
		panic(err)
	}
	defer registry.Close()

	fmt.Println(registry.Backends()) // urutan pilihan yang deterministik

	spec := compute.KernelSpec{
		Operation: compute.OpAdd,
		DType:     dtype.Float32,
		Layout:    tensor.LayoutContiguous,
	}
	if err := spec.Validate(); err != nil {
		panic(err)
	}
	backend, err := registry.Select(spec, compute.Invocation{})
	if err != nil {
		fmt.Println("belum ada backend:", err)
		return
	}
	fmt.Println(backend.Name(), backend.Kind())

	tolerance, ok := compute.DefaultTolerance(compute.OpAdd, dtype.Float32)
	fmt.Println(tolerance.Close(1.0000001, 1.0), ok)

	policy := compute.DefaultExecutionPolicy()
	fmt.Println(policy.EffectiveBLASThreads(), policy.Validate())
	fmt.Println(compute.DetectCPUFeatures())
}
```

## Contracts

- `Run` and `Registry.Execute` accept a `context.Context` and honor cancellation at safe boundaries.
- `Invocation` borrows `Argument` (metadata + storage + offset); a backend must not retain it after `Execute` returns.
- `Registry` selects the first compatible backend in a deterministic registration order; `Close()` stops dispatch and closes optional backends.
- SIMD is enabled via `GOEXPERIMENT=simd` on builds that support it; AMD64 requires AVX2 and ARM64 requires ASIMD. A scalar fallback is mandatory.
- OpenBLAS is opt-in: build tag `gotorch_blas` and `GOTORCH_OPENBLAS_LIBRARY` containing the exact library path.
- `ExecutionPolicy` bounds BLAS threads with `min(BLASThreads, max(1, GOMAXPROCS/GoWorkers))` and does not change the process `GOMAXPROCS`.

## Limitations

- Operations: add, sub, mul, div, neg, exp, log, relu, sum, mean, matmul. Matmul is rank-2 contiguous float32/float64 only for the BLAS path.
- No broadcasting, batched matmul, LAPACK solve/decomposition, or low-precision/complex arithmetic yet.

## See also

- [CPU compute strategy](../../CPU_COMPUTE.md)
- [`scheduler` package](scheduler.md) · [`tensor` package](tensor.md)
