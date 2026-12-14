# Reproducible performance baseline

## Environment

```text
collected_utc=2026-12-14T02:19:53.0886302Z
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
git_head=221d31bfbcd2a2b1a818e5c4b8a6abea60b98a81
git_dirty=true
```

## Results

| Benchmark | ns/op (median) | ns/op CV% | B/op (median) | allocs/op (median) | peak-heap-bytes (median) | Samples |
|---|---:|---:|---:|---:|---:|---:|
| BenchmarkCPUComparativeMatMul/archsimd-cpu/float32/n=256 | 8423922 | 0.43 | 264752 | 22 | 13705216 | 5 |
| BenchmarkCPUComparativeMatMul/purego-reference/float32/n=256 | 9391732 | 1.99 | 1638800 | 22 | 12263424 | 5 |
| BenchmarkCPUElementwise/archsimd-cpu/add/float32/contiguous/n=256 | 11827 | 3.72 | 1360 | 12 | 4808704 | 5 |
| BenchmarkCPUElementwise/archsimd-cpu/add/float32/contiguous/n=4096 | 17654 | 4.22 | 16720 | 12 | 6422528 | 5 |
| BenchmarkCPUElementwise/archsimd-cpu/add/float32/contiguous/n=65536 | 78127 | 11.38 | 262480 | 12 | 10043392 | 5 |
| BenchmarkCPUElementwise/archsimd-cpu/mul/float32/contiguous/n=256 | 12458 | 2.66 | 1360 | 12 | 4792320 | 5 |
| BenchmarkCPUElementwise/archsimd-cpu/mul/float32/contiguous/n=4096 | 18533 | 5.72 | 16720 | 12 | 6340608 | 5 |
| BenchmarkCPUElementwise/archsimd-cpu/mul/float32/contiguous/n=65536 | 88081 | 5.3 | 262480 | 12 | 10305536 | 5 |
| BenchmarkCPUElementwise/purego-reference/add/float32/contiguous/n=256 | 11161 | 0.68 | 640 | 28 | 3940352 | 5 |
| BenchmarkCPUElementwise/purego-reference/add/float32/contiguous/n=4096 | 22072 | 2.71 | 752 | 29 | 4136960 | 5 |
| BenchmarkCPUElementwise/purego-reference/add/float32/contiguous/n=65536 | 239834 | 1.3 | 752 | 29 | 6635520 | 5 |
| BenchmarkCPUElementwise/purego-reference/mul/float32/contiguous/n=256 | 11171 | 7.69 | 640 | 28 | 3940352 | 5 |
| BenchmarkCPUElementwise/purego-reference/mul/float32/contiguous/n=4096 | 23098 | 1.15 | 752 | 29 | 4136960 | 5 |
| BenchmarkCPUElementwise/purego-reference/mul/float32/contiguous/n=65536 | 251796 | 0.53 | 752 | 29 | 6569984 | 5 |
| BenchmarkCPUElementwiseUnary/archsimd-cpu/relu/float32/contiguous/n=65536 | 607721 | 0.84 | 262416 | 9 | 6955008 | 5 |
| BenchmarkCPUElementwiseUnary/purego-reference/relu/float32/contiguous/n=65536 | 233972 | 1.33 | 560 | 15 | 4792320 | 5 |
| BenchmarkCPUMatMulReference/float32/contiguous/n=64 | 216444 | 1.14 | 115088 | 22 | 6840320 | 5 |
| BenchmarkCPUMatMulReference/float32/contiguous/n=8 | 13368 | 2.72 | 3984 | 22 | 5988352 | 5 |
| BenchmarkCPUModelLevel/mlp-small/batch=1/mixed | 47128 | 1.45 | 62256 | 128 | 8429568 | 5 |
| BenchmarkCPUReduction/sum/float32/n=1048576 | 770340 | 1.98 | 32 | 4 | 12500992 | 5 |
| BenchmarkCPUSIMDThreshold/add/float32/n=16 | 12848 | 3.86 | 1008 | 44 | 4308992 | 5 |
| BenchmarkCPUSIMDThreshold/add/float32/n=31 | 12104 | 5.69 | 1008 | 44 | 4308992 | 5 |
| BenchmarkCPUSIMDThreshold/add/float32/n=32 | 13391 | 4.74 | 704 | 23 | 3964928 | 5 |
| BenchmarkCPUSIMDThreshold/add/float32/n=33 | 13017 | 49.38 | 720 | 23 | 3964928 | 5 |
| BenchmarkCPUSIMDThreshold/add/float32/n=64 | 13382 | 1.79 | 832 | 23 | 4005888 | 5 |
| BenchmarkCPUSIMDThreshold/mul/float32/n=16 | 12495 | 5.76 | 1008 | 44 | 4620288 | 5 |
| BenchmarkCPUSIMDThreshold/mul/float32/n=31 | 12141 | 11.47 | 1008 | 44 | 4620288 | 5 |
| BenchmarkCPUSIMDThreshold/mul/float32/n=32 | 13134 | 2.41 | 704 | 23 | 4251648 | 5 |
| BenchmarkCPUSIMDThreshold/mul/float32/n=33 | 12913 | 2.45 | 720 | 23 | 4251648 | 5 |
| BenchmarkCPUSIMDThreshold/mul/float32/n=64 | 13150 | 2.6 | 832 | 23 | 4300800 | 5 |
| BenchmarkCPUSIMDThreshold/sub/float32/n=16 | 12055 | 1.33 | 1008 | 44 | 4300800 | 5 |
| BenchmarkCPUSIMDThreshold/sub/float32/n=31 | 11453 | 1.09 | 1008 | 44 | 4300800 | 5 |
| BenchmarkCPUSIMDThreshold/sub/float32/n=32 | 13159 | 1.35 | 704 | 23 | 3956736 | 5 |
| BenchmarkCPUSIMDThreshold/sub/float32/n=33 | 13005 | 1.14 | 720 | 23 | 3964928 | 5 |
| BenchmarkCPUSIMDThreshold/sub/float32/n=64 | 13665 | 15.85 | 832 | 23 | 4292608 | 5 |
| BenchmarkCPUWorkerScaling/elementwise-add/float32/archsimd-cpu/workers=1 | 74276 | 2.91 | 262480 | 12 | 11706368 | 5 |
| BenchmarkCPUWorkerScaling/elementwise-add/float32/archsimd-cpu/workers=4 | 76067 | 1.89 | 262793 | 20 | 11493376 | 5 |
| BenchmarkCPUWorkerScaling/elementwise-add/float32/purego-reference/workers=1 | 234122 | 1.36 | 752 | 29 | 8740864 | 5 |
| BenchmarkCPUWorkerScaling/elementwise-add/float32/purego-reference/workers=4 | 98423 | 1.64 | 1084 | 37 | 8708096 | 5 |
| BenchmarkCPUWorkerScaling/matmul/float32/archsimd-cpu/workers=1 | 1674137 | 2.85 | 67120 | 22 | 7987200 | 5 |
| BenchmarkCPUWorkerScaling/matmul/float32/archsimd-cpu/workers=4 | 489743 | 6.93 | 70520 | 33 | 8921088 | 5 |
| BenchmarkCPUWorkerScaling/matmul/float32/purego-reference/workers=1 | 1349960 | 0.41 | 426384 | 22 | 8388608 | 5 |
| BenchmarkCPUWorkerScaling/matmul/float32/purego-reference/workers=4 | 629317 | 5.33 | 525017 | 33 | 8355840 | 5 |

Raw output is in `benchmark.txt`; host metadata is in `environment.txt` and `machine.json`; machine-readable results are in `results.json` (schema `gotorch-benchmark/1`).
