# Reproducible performance baseline

## Environment

```text
collected_utc=2026-12-14T03:06:06.1658275Z
go_version=go version go1.27.4 windows/amd64
os=Microsoft Windows 10.0.28000
cpu_model=AMD Ryzen 5 5600G with Radeon Graphics
logical_processors=12
GOOS=windows
GOARCH=amd64
GOAMD64=v1
GOARM64=
GOEXPERIMENT=
CGO_ENABLED=0
filter=Benchmark(CPUElementwise|CPUElementwiseUnary|CPUReduction|CPUMatMulReference|CPUComparativeMatMul|CPUModelLevel|CPUWorkerScaling|CPUSIMDThreshold)
name_filter=^Benchmark(CPUElementwise/(purego-reference|archsimd-cpu)/(add|mul)/float32/contiguous/n=(256|4096|65536)|CPUElementwiseUnary/(purego-reference|archsimd-cpu)/relu/float32/contiguous/n=65536|CPUReduction/sum/float32/n=1048576|CPUMatMulReference/float32/contiguous/n=(8|64)|CPUComparativeMatMul/(purego-reference|archsimd-cpu|openblas-cpu)/float32/n=256|CPUModelLevel/mlp-small/batch=1/mixed|CPUWorkerScaling/(elementwise-add|matmul)/float32/(purego-reference|archsimd-cpu)/workers=(1|4)|CPUSIMDThreshold/(add|sub|mul)/float32/n=(16|31|32|33|64))$
benchtime=200ms
count=5
build_tags=
go_flags=
openblas_library=
packages=./src/compute,./src/memory,./src/scheduler,./src/tensor,./src/compiler,./src/data,./src/quantization
gomaxprocs_env=unset-runtime-default
git_head=4372b786676734d28fa5ab54f5412f430b826dad
git_dirty=false
```

## Results

| Benchmark | ns/op (median) | ns/op CV% | B/op (median) | allocs/op (median) | peak-heap-bytes (median) | Samples |
|---|---:|---:|---:|---:|---:|---:|
| BenchmarkCPUComparativeMatMul/purego-reference/float32/n=256 | 9588742 | 1.77 | 1638800 | 22 | 10846208 | 5 |
| BenchmarkCPUElementwise/purego-reference/add/float32/contiguous/n=256 | 11445 | 2.92 | 640 | 28 | 3555328 | 5 |
| BenchmarkCPUElementwise/purego-reference/add/float32/contiguous/n=4096 | 22399 | 5.97 | 752 | 29 | 3784704 | 5 |
| BenchmarkCPUElementwise/purego-reference/add/float32/contiguous/n=65536 | 235199 | 0.78 | 752 | 29 | 6619136 | 5 |
| BenchmarkCPUElementwise/purego-reference/mul/float32/contiguous/n=256 | 11507 | 1.96 | 640 | 28 | 3932160 | 5 |
| BenchmarkCPUElementwise/purego-reference/mul/float32/contiguous/n=4096 | 23509 | 5.27 | 752 | 29 | 4120576 | 5 |
| BenchmarkCPUElementwise/purego-reference/mul/float32/contiguous/n=65536 | 253500 | 1.23 | 752 | 29 | 6545408 | 5 |
| BenchmarkCPUElementwiseUnary/purego-reference/relu/float32/contiguous/n=65536 | 250905 | 49.01 | 560 | 15 | 4808704 | 5 |
| BenchmarkCPUMatMulReference/float32/contiguous/n=64 | 218191 | 2.18 | 115088 | 22 | 5660672 | 5 |
| BenchmarkCPUMatMulReference/float32/contiguous/n=8 | 13448 | 4.11 | 3984 | 22 | 5095424 | 5 |
| BenchmarkCPUModelLevel/mlp-small/batch=1/mixed | 47131 | 1.89 | 62256 | 128 | 6684672 | 5 |
| BenchmarkCPUReduction/sum/float32/n=1048576 | 776812 | 1.9 | 32 | 4 | 13467648 | 5 |
| BenchmarkCPUWorkerScaling/elementwise-add/float32/purego-reference/workers=1 | 235014 | 1.75 | 752 | 29 | 6021120 | 5 |
| BenchmarkCPUWorkerScaling/elementwise-add/float32/purego-reference/workers=4 | 100924 | 3.57 | 1086 | 37 | 6275072 | 5 |
| BenchmarkCPUWorkerScaling/matmul/float32/purego-reference/workers=1 | 1350481 | 0.44 | 426384 | 22 | 7528448 | 5 |
| BenchmarkCPUWorkerScaling/matmul/float32/purego-reference/workers=4 | 636791 | 7.39 | 525019 | 33 | 7405568 | 5 |

Raw output is in `benchmark.txt`; host metadata is in `environment.txt` and `machine.json`; machine-readable results are in `results.json` (schema `gotorch-benchmark/1`).
