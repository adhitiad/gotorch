# Reproducible performance baseline

## Environment

```text
collected_utc=2026-12-14T11:26:32.0386985Z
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
name_filter=^BenchmarkCPUOpenBLASMatMul/float32/n=(64|256)/go-workers=1/blas-threads=1$
benchtime=200ms
count=5
build_tags=gotorch_blas
go_flags=
openblas_library=C:\Users\humas\AppData\Local\Temp\opencode\openblas-t441\extracted\bin\libopenblas.dll
packages=./src/compute,./src/memory,./src/scheduler,./src/tensor,./src/compiler,./src/data,./src/quantization
gomaxprocs_env=1
git_head=ff46c4694cda400bcead97eaaf7800b4988bc423
git_dirty=false
```

## Results

| Benchmark | ns/op (median) | ns/op CV% | B/op (median) | allocs/op (median) | peak-heap-bytes (median) | Samples |
|---|---:|---:|---:|---:|---:|---:|
| BenchmarkCPUOpenBLASMatMul/float32/n=256/go-workers=1/blas-threads=1 | 1628966 | 33.33 | 858 | 39 | 5537792 | 5 |
| BenchmarkCPUOpenBLASMatMul/float32/n=64/go-workers=1/blas-threads=1 | 51316 | 13.13 | 856 | 39 | 3670016 | 5 |

Raw output is in `benchmark.txt`; host metadata is in `environment.txt` and `machine.json`; machine-readable results are in `results.json` (schema `gotorch-benchmark/1`).
