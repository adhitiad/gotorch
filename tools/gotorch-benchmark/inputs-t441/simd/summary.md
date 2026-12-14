# Reproducible performance baseline

## Environment

```text
collected_utc=2026-12-14T01:06:31.7086227Z
go_version=go version go1.27.4 windows/amd64
os=Microsoft Windows 10.0.28000
cpu_model=AMD Ryzen 5 5600G with Radeon Graphics
logical_processors=12
GOOS=windows
GOARCH=amd64
GOAMD64=v1
GOARM64=
GOEXPERIMENT=simd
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
git_head=f49796ed4489beb3d671968bd07475d87ce1b9dd
git_dirty=true
```

## Results

| Benchmark | ns/op (median) | ns/op CV% | B/op (median) | allocs/op (median) | peak-heap-bytes (median) | Samples |
|---|---:|---:|---:|---:|---:|---:|
| BenchmarkCPUComparativeMatMul/archsimd-cpu/float32/n=256 | 8683981 | 0.17 | 1051184 | 25 | 11911168 | 5 |
| BenchmarkCPUComparativeMatMul/purego-reference/float32/n=256 | 9319944 | 0.53 | 1638800 | 22 | 12156928 | 5 |
| BenchmarkCPUElementwise/archsimd-cpu/add/float32/contiguous/n=256 | 13550 | 3.43 | 4432 | 15 | 5251072 | 5 |
| BenchmarkCPUElementwise/archsimd-cpu/add/float32/contiguous/n=4096 | 41823 | 4.07 | 65872 | 15 | 6365184 | 5 |
| BenchmarkCPUElementwise/archsimd-cpu/add/float32/contiguous/n=65536 | 711182 | 20.17 | 1048912 | 15 | 8224768 | 5 |
| BenchmarkCPUElementwise/archsimd-cpu/mul/float32/contiguous/n=256 | 13338 | 1.78 | 4432 | 15 | 5226496 | 5 |
| BenchmarkCPUElementwise/archsimd-cpu/mul/float32/contiguous/n=4096 | 40282 | 4.4 | 65872 | 15 | 6578176 | 5 |
| BenchmarkCPUElementwise/archsimd-cpu/mul/float32/contiguous/n=65536 | 537542 | 14.25 | 1048912 | 15 | 8216576 | 5 |
| BenchmarkCPUElementwise/purego-reference/add/float32/contiguous/n=256 | 11319 | 3.09 | 640 | 28 | 3678208 | 5 |
| BenchmarkCPUElementwise/purego-reference/add/float32/contiguous/n=4096 | 63919 | 0.44 | 640 | 28 | 4022272 | 5 |
| BenchmarkCPUElementwise/purego-reference/add/float32/contiguous/n=65536 | 1046277 | 9.84 | 640 | 28 | 6225920 | 5 |
| BenchmarkCPUElementwise/purego-reference/mul/float32/contiguous/n=256 | 11973 | 27.17 | 640 | 28 | 3670016 | 5 |
| BenchmarkCPUElementwise/purego-reference/mul/float32/contiguous/n=4096 | 65029 | 12.4 | 640 | 28 | 4030464 | 5 |
| BenchmarkCPUElementwise/purego-reference/mul/float32/contiguous/n=65536 | 926445 | 0.82 | 640 | 28 | 6217728 | 5 |
| BenchmarkCPUElementwiseUnary/archsimd-cpu/relu/float32/contiguous/n=65536 | 849825 | 11.27 | 786704 | 11 | 8019968 | 5 |
| BenchmarkCPUElementwiseUnary/purego-reference/relu/float32/contiguous/n=65536 | 711137 | 0.6 | 448 | 14 | 4292608 | 5 |
| BenchmarkCPUMatMulReference/float32/contiguous/n=64 | 210248 | 0.94 | 115088 | 22 | 6701056 | 5 |
| BenchmarkCPUMatMulReference/float32/contiguous/n=8 | 13019 | 0.7 | 3984 | 22 | 5799936 | 5 |
| BenchmarkCPUModelLevel/mlp-small/batch=1/mixed | 45122 | 1.59 | 62256 | 128 | 8454144 | 5 |
| BenchmarkCPUReduction/sum/float32/n=1048576 | 4172259 | 1.5 | 8388648 | 5 | 24289280 | 5 |
| BenchmarkCPUSIMDThreshold/add/float32/n=16 | 11843 | 1.74 | 1008 | 44 | 3989504 | 5 |
| BenchmarkCPUSIMDThreshold/add/float32/n=31 | 11436 | 3 | 1008 | 44 | 3989504 | 5 |
| BenchmarkCPUSIMDThreshold/add/float32/n=32 | 13107 | 0.51 | 1088 | 26 | 4030464 | 5 |
| BenchmarkCPUSIMDThreshold/add/float32/n=33 | 13183 | 6.16 | 1152 | 26 | 4071424 | 5 |
| BenchmarkCPUSIMDThreshold/add/float32/n=64 | 12918 | 0.88 | 1600 | 26 | 4251648 | 5 |
| BenchmarkCPUSIMDThreshold/mul/float32/n=16 | 11792 | 1.11 | 1008 | 44 | 4456448 | 5 |
| BenchmarkCPUSIMDThreshold/mul/float32/n=31 | 11088 | 1.32 | 1008 | 44 | 4456448 | 5 |
| BenchmarkCPUSIMDThreshold/mul/float32/n=32 | 12880 | 0.7 | 1088 | 26 | 4415488 | 5 |
| BenchmarkCPUSIMDThreshold/mul/float32/n=33 | 12942 | 0.2 | 1152 | 26 | 4464640 | 5 |
| BenchmarkCPUSIMDThreshold/mul/float32/n=64 | 12719 | 0.81 | 1600 | 26 | 4677632 | 5 |
| BenchmarkCPUSIMDThreshold/sub/float32/n=16 | 11720 | 0.57 | 1008 | 44 | 4456448 | 5 |
| BenchmarkCPUSIMDThreshold/sub/float32/n=31 | 11101 | 1.16 | 1008 | 44 | 4456448 | 5 |
| BenchmarkCPUSIMDThreshold/sub/float32/n=32 | 12892 | 0.47 | 1088 | 26 | 4415488 | 5 |
| BenchmarkCPUSIMDThreshold/sub/float32/n=33 | 12904 | 0.4 | 1152 | 26 | 4448256 | 5 |
| BenchmarkCPUSIMDThreshold/sub/float32/n=64 | 12871 | 0.61 | 1600 | 26 | 4661248 | 5 |
| BenchmarkCPUWorkerScaling/elementwise-add/float32/archsimd-cpu/workers=1 | 301328 | 3.01 | 1048912 | 15 | 12050432 | 5 |
| BenchmarkCPUWorkerScaling/elementwise-add/float32/archsimd-cpu/workers=4 | 314979 | 6.51 | 1049236 | 23 | 12525568 | 5 |
| BenchmarkCPUWorkerScaling/elementwise-add/float32/purego-reference/workers=1 | 904172 | 0.47 | 640 | 28 | 6643712 | 5 |
| BenchmarkCPUWorkerScaling/elementwise-add/float32/purego-reference/workers=4 | 318071 | 10.12 | 968 | 36 | 8626176 | 5 |
| BenchmarkCPUWorkerScaling/matmul/float32/archsimd-cpu/workers=1 | 1711056 | 4.01 | 263728 | 25 | 8790016 | 5 |
| BenchmarkCPUWorkerScaling/matmul/float32/archsimd-cpu/workers=4 | 551738 | 1.3 | 267130 | 36 | 8577024 | 5 |
| BenchmarkCPUWorkerScaling/matmul/float32/purego-reference/workers=1 | 1322552 | 0.53 | 426384 | 22 | 8650752 | 5 |
| BenchmarkCPUWorkerScaling/matmul/float32/purego-reference/workers=4 | 572171 | 2.73 | 525019 | 33 | 9412608 | 5 |

Raw output is in `benchmark.txt`; host metadata is in `environment.txt` and `machine.json`; machine-readable results are in `results.json` (schema `gotorch-benchmark/1`).
