# Reproducible performance baseline

## Environment

```text
collected_utc=2026-12-14T10:46:10.8676450Z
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
filter=BenchmarkCPUOpenBLASMatMul
name_filter=^BenchmarkCPUOpenBLASMatMul/float32/n=(64|256)/go-workers=(1|4)/blas-threads=(1|4)$
benchtime=200ms
count=5
build_tags=gotorch_blas
go_flags=
openblas_library=C:\Users\humas\AppData\Local\Temp\opencode\openblas-t441\extracted\bin\libopenblas.dll
packages=./src/compute,./src/memory,./src/scheduler,./src/tensor,./src/compiler,./src/data,./src/quantization
gomaxprocs_env=unset-runtime-default
git_head=ff46c4694cda400bcead97eaaf7800b4988bc423
git_dirty=false
```

## Results

| Benchmark | ns/op (median) | ns/op CV% | B/op (median) | allocs/op (median) | peak-heap-bytes (median) | Samples |
|---|---:|---:|---:|---:|---:|---:|
| BenchmarkCPUOpenBLASMatMul/float32/n=256/go-workers=1/blas-threads=1 | 9549462 | 164.07 | 966 | 39 | 9986048 | 5 |
| BenchmarkCPUOpenBLASMatMul/float32/n=256/go-workers=1/blas-threads=4 | 63388470 | 36.3 | 1085 | 39 | 7217152 | 5 |
| BenchmarkCPUOpenBLASMatMul/float32/n=256/go-workers=4/blas-threads=1 | 10566037 | 31.64 | 937 | 39 | 9068544 | 5 |
| BenchmarkCPUOpenBLASMatMul/float32/n=256/go-workers=4/blas-threads=4 | 85234544 | 66.24 | 1032 | 39 | 8863744 | 5 |
| BenchmarkCPUOpenBLASMatMul/float32/n=64/go-workers=1/blas-threads=1 | 10802915 | 12.03 | 861 | 39 | 2908160 | 5 |
| BenchmarkCPUOpenBLASMatMul/float32/n=64/go-workers=1/blas-threads=4 | 8112561 | 40.08 | 858 | 39 | 2973696 | 5 |
| BenchmarkCPUOpenBLASMatMul/float32/n=64/go-workers=4/blas-threads=1 | 11742334 | 60.84 | 894 | 39 | 3489792 | 5 |
| BenchmarkCPUOpenBLASMatMul/float32/n=64/go-workers=4/blas-threads=4 | 2991343 | 85.77 | 859 | 39 | 4005888 | 5 |

Raw output is in `benchmark.txt`; host metadata is in `environment.txt` and `machine.json`; machine-readable results are in `results.json` (schema `gotorch-benchmark/1`).
