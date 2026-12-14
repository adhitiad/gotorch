# Reproducible performance baseline

## Environment

```text
collected_utc=2026-12-14T02:07:11.2323360Z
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
git_head=f49796ed4489beb3d671968bd07475d87ce1b9dd
git_dirty=true
```

## Results

| Benchmark | ns/op (median) | ns/op CV% | B/op (median) | allocs/op (median) | peak-heap-bytes (median) | Samples |
|---|---:|---:|---:|---:|---:|---:|
| BenchmarkCPUComparativeMatMul/purego-reference/float32/n=256 | 9496268 | 2.48 | 1638800 | 22 | 10838016 | 5 |
| BenchmarkCPUElementwise/purego-reference/add/float32/contiguous/n=256 | 11179 | 2.56 | 640 | 28 | 3530752 | 5 |
| BenchmarkCPUElementwise/purego-reference/add/float32/contiguous/n=4096 | 22724 | 1.87 | 752 | 29 | 3751936 | 5 |
| BenchmarkCPUElementwise/purego-reference/add/float32/contiguous/n=65536 | 237355 | 3.92 | 752 | 29 | 6553600 | 5 |
| BenchmarkCPUElementwise/purego-reference/mul/float32/contiguous/n=256 | 11848 | 6.16 | 640 | 28 | 3883008 | 5 |
| BenchmarkCPUElementwise/purego-reference/mul/float32/contiguous/n=4096 | 22925 | 1 | 752 | 29 | 4079616 | 5 |
| BenchmarkCPUElementwise/purego-reference/mul/float32/contiguous/n=65536 | 250217 | 1.22 | 752 | 29 | 6578176 | 5 |
| BenchmarkCPUElementwiseUnary/purego-reference/relu/float32/contiguous/n=65536 | 228535 | 0.97 | 560 | 15 | 4784128 | 5 |
| BenchmarkCPUMatMulReference/float32/contiguous/n=64 | 219457 | 2.76 | 115088 | 22 | 5734400 | 5 |
| BenchmarkCPUMatMulReference/float32/contiguous/n=8 | 13493 | 1.1 | 3984 | 22 | 5013504 | 5 |
| BenchmarkCPUModelLevel/mlp-small/batch=1/mixed | 48590 | 2.83 | 62256 | 128 | 6676480 | 5 |
| BenchmarkCPUReduction/sum/float32/n=1048576 | 777983 | 3.2 | 32 | 4 | 13418496 | 5 |
| BenchmarkCPUWorkerScaling/elementwise-add/float32/purego-reference/workers=1 | 233658 | 1.81 | 752 | 29 | 6037504 | 5 |
| BenchmarkCPUWorkerScaling/elementwise-add/float32/purego-reference/workers=4 | 99219 | 5.01 | 1081 | 37 | 6225920 | 5 |
| BenchmarkCPUWorkerScaling/matmul/float32/purego-reference/workers=1 | 1378043 | 1.34 | 426384 | 22 | 7487488 | 5 |
| BenchmarkCPUWorkerScaling/matmul/float32/purego-reference/workers=4 | 666991 | 4.06 | 525017 | 33 | 7323648 | 5 |

Raw output is in `benchmark.txt`; host metadata is in `environment.txt` and `machine.json`; machine-readable results are in `results.json` (schema `gotorch-benchmark/1`).
