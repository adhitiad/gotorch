# `compute` package

> Status: `Implemented` · Import: `github.com/adhitiad/gotorch/src/compute`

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
 DType: dtype.Float32,
 Layout: tensor.LayoutContiguous,
	}
	if err := spec.Validate(); err != nil {
 panic(err)
	}
	backend, err := registry.Select(spec, compute.Invocation{})
	if err != nil {
 fmt.Println("belum ada backend:", err)
 return
	}
	fmt.Println(backend.Name, backend.Kind)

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
- `Registry` selects the first compatible backend in deterministic precedence order (explicit kernel precedence, registration order breaks ties); `Close` stops dispatch and closes optional backends.
- SIMD is enabled via `GOEXPERIMENT=simd` on builds that support it; AMD64 requires AVX2 and ARM64 requires ASIMD. A scalar fallback is mandatory.
- OpenBLAS is opt-in: build tag `gotorch_blas` and `GOTORCH_OPENBLAS_LIBRARY` containing the exact library path.
- `RemoteBackend` (`BackendRemoteProcess`) is an opt-in backend that delegates only float32/float64 rank-2 matmul to a process-isolated worker (for example the Rust worker in `tools/rust-adapter-worker/`) over the `adapterproto` protocol. It is never selected by the default registry, and a configured fallback (typically the Pure Go reference) executes whenever the remote call fails. Measured end-to-end benefit is consistent only at larger sizes (about 2x at n=512 on the recorded host; marginal at n=256, slower at n=128); see the polyglot guide.
- `ExecutionPolicy` bounds BLAS threads with `min(BLASThreads, max(1, GOMAXPROCS/GoWorkers))` and does not change the process `GOMAXPROCS`.

- Packed GGML kernels (`PackedDot`/`PackedMatVec`) consume packed weight bytes directly per row without dequantizing the full matrix; unsupported types fail explicitly.

## Limitations

- Operations: add, sub, mul, div, neg, exp, log, relu, abs, sqrt, sigmoid, tanh, gt, lt, eq, max, min, sum, mean, sum_axes, mean_axes, matmul, concat, stack, split, where, gather, scatter. Compute matmul is rank-2; `linalg.MatMul` additionally supports batch broadcasting.
- Binary operations broadcast. FP16/BF16 are supported by the Pure Go reference backend only; SIMD, BLAS and autograd remain float32/float64. An optional LAPACK adapter (`LAPACKDense`) provides Solve, Cholesky and LeastSquares. Complex arithmetic has no compute path.

## See also

- [CPU compute strategy](../../guides/CPU_COMPUTE.md)
- [`scheduler` package](scheduler.md) · [`tensor` package](tensor.md)
