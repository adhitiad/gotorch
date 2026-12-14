# Reproducible performance baseline

## Environment

```text
collected_utc=2026-12-14T03:09:36.1814945Z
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
git_head=4372b786676734d28fa5ab54f5412f430b826dad
git_dirty=false
```

## Results

| Benchmark | ns/op (median) | ns/op CV% | B/op (median) | allocs/op (median) | peak-heap-bytes (median) | Samples |
|---|---:|---:|---:|---:|---:|---:|
| BenchmarkCPUComparativeMatMul/archsimd-cpu/float32/n=256 | 8522478 | 0.59 | 264752 | 22 | 13664256 | 5 |
| BenchmarkCPUComparativeMatMul/purego-reference/float32/n=256 | 9539320 | 2.19 | 1638800 | 22 | 12238848 | 5 |
| BenchmarkCPUElementwise/archsimd-cpu/add/float32/contiguous/n=256 | 12013 | 2.17 | 1360 | 12 | 4751360 | 5 |
| BenchmarkCPUElementwise/archsimd-cpu/add/float32/contiguous/n=4096 | 16938 | 2.65 | 16720 | 12 | 6291456 | 5 |
| BenchmarkCPUElementwise/archsimd-cpu/add/float32/contiguous/n=65536 | 82902 | 7.18 | 262480 | 12 | 9994240 | 5 |
| BenchmarkCPUElementwise/archsimd-cpu/mul/float32/contiguous/n=256 | 11865 | 0.84 | 1360 | 12 | 4743168 | 5 |
| BenchmarkCPUElementwise/archsimd-cpu/mul/float32/contiguous/n=4096 | 17085 | 3.52 | 16720 | 12 | 6356992 | 5 |
| BenchmarkCPUElementwise/archsimd-cpu/mul/float32/contiguous/n=65536 | 81006 | 4.46 | 262480 | 12 | 9986048 | 5 |
| BenchmarkCPUElementwise/purego-reference/add/float32/contiguous/n=256 | 11146 | 1.78 | 640 | 28 | 3833856 | 5 |
| BenchmarkCPUElementwise/purego-reference/add/float32/contiguous/n=4096 | 21831 | 3.22 | 752 | 29 | 4038656 | 5 |
| BenchmarkCPUElementwise/purego-reference/add/float32/contiguous/n=65536 | 239130 | 1.26 | 752 | 29 | 6561792 | 5 |
| BenchmarkCPUElementwise/purego-reference/mul/float32/contiguous/n=256 | 11049 | 1.29 | 640 | 28 | 3850240 | 5 |
| BenchmarkCPUElementwise/purego-reference/mul/float32/contiguous/n=4096 | 23026 | 0.75 | 752 | 29 | 4046848 | 5 |
| BenchmarkCPUElementwise/purego-reference/mul/float32/contiguous/n=65536 | 252148 | 0.93 | 752 | 29 | 6529024 | 5 |
| BenchmarkCPUElementwiseUnary/archsimd-cpu/relu/float32/contiguous/n=65536 | 601990 | 1.85 | 262416 | 9 | 6856704 | 5 |
| BenchmarkCPUElementwiseUnary/purego-reference/relu/float32/contiguous/n=65536 | 231802 | 1.11 | 560 | 15 | 4775936 | 5 |
| BenchmarkCPUMatMulReference/float32/contiguous/n=64 | 218843 | 3.04 | 115088 | 22 | 6799360 | 5 |
| BenchmarkCPUMatMulReference/float32/contiguous/n=8 | 12887 | 2.72 | 3984 | 22 | 5931008 | 5 |
| BenchmarkCPUModelLevel/mlp-small/batch=1/mixed | 48218 | 1.55 | 62256 | 128 | 8396800 | 5 |
| BenchmarkCPUReduction/sum/float32/n=1048576 | 776325 | 2.11 | 32 | 4 | 12451840 | 5 |
| BenchmarkCPUSIMDThreshold/add/float32/n=16 | 12105 | 2.36 | 1008 | 44 | 4243456 | 5 |
| BenchmarkCPUSIMDThreshold/add/float32/n=31 | 11307 | 1.21 | 1008 | 44 | 4243456 | 5 |
| BenchmarkCPUSIMDThreshold/add/float32/n=32 | 12715 | 1.57 | 704 | 23 | 3891200 | 5 |
| BenchmarkCPUSIMDThreshold/add/float32/n=33 | 12622 | 2.18 | 720 | 23 | 3907584 | 5 |
| BenchmarkCPUSIMDThreshold/add/float32/n=64 | 13048 | 1.81 | 832 | 23 | 3964928 | 5 |
| BenchmarkCPUSIMDThreshold/mul/float32/n=16 | 12118 | 1.52 | 1008 | 44 | 4562944 | 5 |
| BenchmarkCPUSIMDThreshold/mul/float32/n=31 | 11457 | 1.01 | 1008 | 44 | 4579328 | 5 |
| BenchmarkCPUSIMDThreshold/mul/float32/n=32 | 12796 | 0.84 | 704 | 23 | 4210688 | 5 |
| BenchmarkCPUSIMDThreshold/mul/float32/n=33 | 12830 | 2.41 | 720 | 23 | 4235264 | 5 |
| BenchmarkCPUSIMDThreshold/mul/float32/n=64 | 13253 | 1.54 | 832 | 23 | 4276224 | 5 |
| BenchmarkCPUSIMDThreshold/sub/float32/n=16 | 12049 | 2.31 | 1008 | 44 | 4243456 | 5 |
| BenchmarkCPUSIMDThreshold/sub/float32/n=31 | 11340 | 0.93 | 1008 | 44 | 4251648 | 5 |
| BenchmarkCPUSIMDThreshold/sub/float32/n=32 | 12743 | 0.76 | 704 | 23 | 3899392 | 5 |
| BenchmarkCPUSIMDThreshold/sub/float32/n=33 | 12584 | 0.78 | 720 | 23 | 3907584 | 5 |
| BenchmarkCPUSIMDThreshold/sub/float32/n=64 | 12826 | 0.59 | 832 | 23 | 3964928 | 5 |
| BenchmarkCPUWorkerScaling/elementwise-add/float32/archsimd-cpu/workers=1 | 75346 | 2.21 | 262480 | 12 | 11919360 | 5 |
| BenchmarkCPUWorkerScaling/elementwise-add/float32/archsimd-cpu/workers=4 | 78827 | 1.09 | 262793 | 20 | 11714560 | 5 |
| BenchmarkCPUWorkerScaling/elementwise-add/float32/purego-reference/workers=1 | 237168 | 0.71 | 752 | 29 | 8667136 | 5 |
| BenchmarkCPUWorkerScaling/elementwise-add/float32/purego-reference/workers=4 | 99419 | 3.7 | 1082 | 37 | 8658944 | 5 |
| BenchmarkCPUWorkerScaling/matmul/float32/archsimd-cpu/workers=1 | 1654822 | 0.45 | 67120 | 22 | 7962624 | 5 |
| BenchmarkCPUWorkerScaling/matmul/float32/archsimd-cpu/workers=4 | 485888 | 0.62 | 70520 | 33 | 7929856 | 5 |
| BenchmarkCPUWorkerScaling/matmul/float32/purego-reference/workers=1 | 1350976 | 0.72 | 426384 | 22 | 8364032 | 5 |
| BenchmarkCPUWorkerScaling/matmul/float32/purego-reference/workers=4 | 641430 | 16.37 | 525017 | 33 | 8437760 | 5 |

Raw output is in `benchmark.txt`; host metadata is in `environment.txt` and `machine.json`; machine-readable results are in `results.json` (schema `gotorch-benchmark/1`).
