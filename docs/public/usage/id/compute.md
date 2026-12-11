# Paket `compute`

> Status: `Implemented` · Import: `github.com/adhitiad/gotorch/src/compute`

## Ringkasan

`compute` mendefinisikan kontrak kernel dan registry backend. Jalur referensi Pure Go selalu tersedia; SIMD dan OpenBLAS adalah jalur opsional yang dipilih berdasarkan `KernelSpec` dan `Invocation`.

## Pemakaian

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

## Kontrak

- `Run` dan `Registry.Execute` menerima `context.Context` dan menghormati pembatalan di batas aman.
- `Invocation` meminjam `Argument` (metadata + storage + offset); backend tidak boleh menyimpannya setelah `Execute` kembali.
- `Registry` memilih backend pertama yang kompatibel dalam urutan precedence yang deterministik (precedence kernel eksplisit, urutan pendaftaran memecahkan seri); `Close` menghentikan dispatch dan menutup backend opsional.
- SIMD diaktifkan lewat `GOEXPERIMENT=simd` pada build yang mendukungnya; AMD64 memerlukan AVX2, ARM64 memerlukan ASIMD. Fallback scalar wajib.
- OpenBLAS bersifat opt-in: tag build `gotorch_blas` dan `GOTORCH_OPENBLAS_LIBRARY` berisi path pustaka yang tepat.
- `RemoteBackend` (`BackendRemoteProcess`) adalah backend opt-in yang mendelegasikan hanya matmul float32/float64 rank-2 ke worker proses terpisah (misalnya worker Rust di `tools/rust-adapter-worker/`) lewat protokol `adapterproto`. Backend ini tidak pernah dipilih registry bawaan, dan fallback yang dikonfigurasi (biasanya referensi Pure Go) dijalankan setiap kali panggilan remote gagal. Manfaat end-to-end terukur konsisten hanya pada ukuran lebih besar (sekitar 2x pada n=512 di host tercatat; marginal pada n=256, lebih lambat pada n=128); lihat panduan polyglot.
- `ExecutionPolicy` membatasi thread BLAS dengan `min(BLASThreads, max(1, GOMAXPROCS/GoWorkers))` dan tidak mengubah `GOMAXPROCS` proses.

- Kernel packed GGML (`PackedDot`/`PackedMatVec`) mengonsumsi byte bobot packed langsung per baris tanpa mendekuantisasi matriks penuh; tipe yang tidak didukung gagal eksplisit.

## Batasan

- Operasi: add, sub, mul, div, neg, exp, log, relu, abs, sqrt, sigmoid, tanh, gt, lt, eq, max, min, sum, mean, sum_axes, mean_axes, matmul, concat, stack, split, where, gather, scatter. Matmul di compute adalah rank-2; `linalg.MatMul` juga mendukung batch broadcast.
- Operasi biner mendukung broadcast. FP16/BF16 hanya didukung backend reference Pure Go; SIMD, BLAS, dan autograd tetap float32/float64. Adapter LAPACK opsional (`LAPACKDense`) menyediakan Solve, Cholesky, dan LeastSquares. Aritmetika kompleks belum memiliki jalur compute.

## Lihat juga

- [Strategi CPU Compute](../../guides/CPU_COMPUTE.md)
- [Paket `scheduler`](scheduler.md) · [Paket `tensor`](tensor.md)
