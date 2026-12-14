# Reproducible performance baseline

## Environment

```text
collected_utc=2026-12-14T01:03:15.3144207Z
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
| BenchmarkCPUComparativeMatMul/purego-reference/float32/n=256 | 9292162 | 0.47 | 1638800 | 22 | 10592256 | 5 |
| BenchmarkCPUElementwise/purego-reference/add/float32/contiguous/n=256 | 10978 | 0.91 | 640 | 28 | 3383296 | 5 |
| BenchmarkCPUElementwise/purego-reference/add/float32/contiguous/n=4096 | 63052 | 0.34 | 640 | 28 | 3743744 | 5 |
| BenchmarkCPUElementwise/purego-reference/add/float32/contiguous/n=65536 | 901884 | 0.51 | 640 | 28 | 6455296 | 5 |
| BenchmarkCPUElementwise/purego-reference/mul/float32/contiguous/n=256 | 10895 | 0.53 | 640 | 28 | 3710976 | 5 |
| BenchmarkCPUElementwise/purego-reference/mul/float32/contiguous/n=4096 | 64161 | 0.47 | 640 | 28 | 4063232 | 5 |
| BenchmarkCPUElementwise/purego-reference/mul/float32/contiguous/n=65536 | 917857 | 1.52 | 640 | 28 | 6283264 | 5 |
| BenchmarkCPUElementwiseUnary/purego-reference/relu/float32/contiguous/n=65536 | 726150 | 1.6 | 448 | 14 | 4358144 | 5 |
| BenchmarkCPUMatMulReference/float32/contiguous/n=64 | 213501 | 2.62 | 115088 | 22 | 5464064 | 5 |
| BenchmarkCPUMatMulReference/float32/contiguous/n=8 | 12770 | 1.15 | 3984 | 22 | 4816896 | 5 |
| BenchmarkCPUModelLevel/mlp-small/batch=1/mixed | 45934 | 1.21 | 62256 | 128 | 6471680 | 5 |
| BenchmarkCPUReduction/sum/float32/n=1048576 | 4148858 | 0.99 | 8388648 | 5 | 23756800 | 5 |
| BenchmarkCPUWorkerScaling/elementwise-add/float32/purego-reference/workers=1 | 905074 | 1.18 | 640 | 28 | 5423104 | 5 |
| BenchmarkCPUWorkerScaling/elementwise-add/float32/purego-reference/workers=4 | 278772 | 1.16 | 971 | 36 | 6078464 | 5 |
| BenchmarkCPUWorkerScaling/matmul/float32/purego-reference/workers=1 | 1324243 | 0.94 | 426384 | 22 | 6791168 | 5 |
| BenchmarkCPUWorkerScaling/matmul/float32/purego-reference/workers=4 | 595545 | 5.87 | 525032 | 33 | 7159808 | 5 |

Raw output is in `benchmark.txt`; host metadata is in `environment.txt` and `machine.json`; machine-readable results are in `results.json` (schema `gotorch-benchmark/1`).
