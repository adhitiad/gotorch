# Reproducible performance baseline

## Environment

```text
collected_utc=2026-12-14T12:05:53.7019751Z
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
filter=BenchmarkCPUComparativeMatMul
name_filter=^BenchmarkCPUComparativeMatMul/purego-reference/float32/n=(64|256)$
benchtime=200ms
count=5
build_tags=
go_flags=
openblas_library=
packages=./src/compute,./src/memory,./src/scheduler,./src/tensor,./src/compiler,./src/data,./src/quantization
gomaxprocs_env=1
git_head=ff46c4694cda400bcead97eaaf7800b4988bc423
git_dirty=false
```

## Results

| Benchmark | ns/op (median) | ns/op CV% | B/op (median) | allocs/op (median) | peak-heap-bytes (median) | Samples |
|---|---:|---:|---:|---:|---:|---:|
| BenchmarkCPUComparativeMatMul/purego-reference/float32/n=256 | 58858775 | 38.26 | 66096 | 27 | 6004736 | 5 |
| BenchmarkCPUComparativeMatMul/purego-reference/float32/n=64 | 1546212 | 22.7 | 16944 | 27 | 4243456 | 5 |

Raw output is in `benchmark.txt`; host metadata is in `environment.txt` and `machine.json`; machine-readable results are in `results.json` (schema `gotorch-benchmark/1`).
