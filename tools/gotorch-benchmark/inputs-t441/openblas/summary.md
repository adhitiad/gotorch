# Reproducible performance baseline

## Environment

```text
collected_utc=2026-12-14T01:12:56.2786924Z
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
filter=Benchmark(CPUOpenBLASMatMul|CPUComparativeMatMul)
name_filter=^Benchmark(CPUOpenBLASMatMul/.*|CPUComparativeMatMul/(purego-reference|openblas-cpu)/float32/n=256)$
benchtime=200ms
count=5
build_tags=gotorch_blas
go_flags=
openblas_library=C:\Users\humas\AppData\Local\Temp\opencode\openblas-t441\extracted\bin\libopenblas.dll
packages=./src/compute,./src/memory,./src/scheduler,./src/tensor,./src/compiler,./src/data,./src/quantization
gomaxprocs_env=unset-runtime-default
git_head=f49796ed4489beb3d671968bd07475d87ce1b9dd
git_dirty=true
```

## Results

| Benchmark | ns/op (median) | ns/op CV% | B/op (median) | allocs/op (median) | peak-heap-bytes (median) | Samples |
|---|---:|---:|---:|---:|---:|---:|
| BenchmarkCPUComparativeMatMul/openblas-cpu/float32/n=256 | 597039 | 5.16 | 1574369 | 41 | 9330688 | 5 |
| BenchmarkCPUComparativeMatMul/purego-reference/float32/n=256 | 9390524 | 0.81 | 1638800 | 22 | 10641408 | 5 |
| BenchmarkCPUOpenBLASMatMul/float32/n=128/go-workers=1/blas-threads=1 | 529079 | 18.41 | 394297 | 41 | 6176768 | 5 |
| BenchmarkCPUOpenBLASMatMul/float32/n=128/go-workers=1/blas-threads=2 | 490319 | 12.34 | 394296 | 41 | 6184960 | 5 |
| BenchmarkCPUOpenBLASMatMul/float32/n=128/go-workers=1/blas-threads=4 | 513419 | 16.01 | 394296 | 41 | 5971968 | 5 |
| BenchmarkCPUOpenBLASMatMul/float32/n=128/go-workers=2/blas-threads=1 | 312130 | 15.93 | 394291 | 41 | 7561216 | 5 |
| BenchmarkCPUOpenBLASMatMul/float32/n=128/go-workers=2/blas-threads=2 | 356093 | 6.77 | 394288 | 41 | 7692288 | 5 |
| BenchmarkCPUOpenBLASMatMul/float32/n=128/go-workers=2/blas-threads=4 | 343406 | 13.94 | 394294 | 41 | 7700480 | 5 |
| BenchmarkCPUOpenBLASMatMul/float32/n=128/go-workers=4/blas-threads=1 | 223055 | 4.87 | 394289 | 41 | 9732096 | 5 |
| BenchmarkCPUOpenBLASMatMul/float32/n=128/go-workers=4/blas-threads=2 | 206301 | 7.44 | 394290 | 41 | 9871360 | 5 |
| BenchmarkCPUOpenBLASMatMul/float32/n=128/go-workers=4/blas-threads=4 | 202200 | 7.25 | 394288 | 41 | 9797632 | 5 |
| BenchmarkCPUOpenBLASMatMul/float32/n=256/go-workers=1/blas-threads=1 | 1265754 | 22.76 | 1574547 | 42 | 8167424 | 5 |
| BenchmarkCPUOpenBLASMatMul/float32/n=256/go-workers=1/blas-threads=2 | 864356 | 18.04 | 1574518 | 42 | 8183808 | 5 |
| BenchmarkCPUOpenBLASMatMul/float32/n=256/go-workers=1/blas-threads=4 | 933459 | 21.38 | 1574507 | 42 | 8192000 | 5 |
| BenchmarkCPUOpenBLASMatMul/float32/n=256/go-workers=2/blas-threads=1 | 691472 | 10.13 | 1574389 | 42 | 12156928 | 5 |
| BenchmarkCPUOpenBLASMatMul/float32/n=256/go-workers=2/blas-threads=2 | 551952 | 6.59 | 1574319 | 42 | 12468224 | 5 |
| BenchmarkCPUOpenBLASMatMul/float32/n=256/go-workers=2/blas-threads=4 | 505253 | 8.31 | 1574317 | 42 | 12468224 | 5 |
| BenchmarkCPUOpenBLASMatMul/float32/n=256/go-workers=4/blas-threads=1 | 531157 | 7.14 | 1574193 | 42 | 16130048 | 5 |
| BenchmarkCPUOpenBLASMatMul/float32/n=256/go-workers=4/blas-threads=2 | 374168 | 6.83 | 1574250 | 42 | 17203200 | 5 |
| BenchmarkCPUOpenBLASMatMul/float32/n=256/go-workers=4/blas-threads=4 | 372267 | 8.66 | 1574204 | 42 | 19349504 | 5 |
| BenchmarkCPUOpenBLASMatMul/float32/n=32/go-workers=1/blas-threads=1 | 28328 | 5.85 | 25359 | 41 | 4800512 | 5 |
| BenchmarkCPUOpenBLASMatMul/float32/n=32/go-workers=1/blas-threads=2 | 31233 | 30.15 | 25359 | 41 | 4792320 | 5 |
| BenchmarkCPUOpenBLASMatMul/float32/n=32/go-workers=1/blas-threads=4 | 43290 | 12.38 | 25360 | 41 | 4800512 | 5 |
| BenchmarkCPUOpenBLASMatMul/float32/n=32/go-workers=2/blas-threads=1 | 50567 | 5.21 | 25371 | 41 | 4833280 | 5 |
| BenchmarkCPUOpenBLASMatMul/float32/n=32/go-workers=2/blas-threads=2 | 55944 | 8.67 | 25372 | 41 | 4866048 | 5 |
| BenchmarkCPUOpenBLASMatMul/float32/n=32/go-workers=2/blas-threads=4 | 59902 | 4.96 | 25373 | 41 | 4866048 | 5 |
| BenchmarkCPUOpenBLASMatMul/float32/n=32/go-workers=4/blas-threads=1 | 53347 | 9.63 | 25376 | 41 | 4988928 | 5 |
| BenchmarkCPUOpenBLASMatMul/float32/n=32/go-workers=4/blas-threads=2 | 58537 | 4.61 | 25376 | 41 | 4997120 | 5 |
| BenchmarkCPUOpenBLASMatMul/float32/n=32/go-workers=4/blas-threads=4 | 51359 | 8.62 | 25375 | 41 | 5152768 | 5 |
| BenchmarkCPUOpenBLASMatMul/float64/n=128/go-workers=1/blas-threads=1 | 610228 | 15.82 | 787694 | 41 | 7790592 | 5 |
| BenchmarkCPUOpenBLASMatMul/float64/n=128/go-workers=1/blas-threads=2 | 537504 | 4.54 | 787701 | 41 | 7929856 | 5 |
| BenchmarkCPUOpenBLASMatMul/float64/n=128/go-workers=1/blas-threads=4 | 484408 | 20.3 | 787695 | 41 | 7938048 | 5 |
| BenchmarkCPUOpenBLASMatMul/float64/n=128/go-workers=2/blas-threads=1 | 358525 | 9.83 | 787647 | 42 | 10715136 | 5 |
| BenchmarkCPUOpenBLASMatMul/float64/n=128/go-workers=2/blas-threads=2 | 306859 | 7.54 | 787634 | 41 | 10600448 | 5 |
| BenchmarkCPUOpenBLASMatMul/float64/n=128/go-workers=2/blas-threads=4 | 294800 | 16.7 | 787613 | 41 | 11141120 | 5 |
| BenchmarkCPUOpenBLASMatMul/float64/n=128/go-workers=4/blas-threads=1 | 226220 | 6.49 | 787581 | 42 | 14065664 | 5 |
| BenchmarkCPUOpenBLASMatMul/float64/n=128/go-workers=4/blas-threads=2 | 239459 | 7.64 | 787592 | 42 | 14950400 | 5 |
| BenchmarkCPUOpenBLASMatMul/float64/n=128/go-workers=4/blas-threads=4 | 255932 | 6.07 | 787588 | 42 | 14884864 | 5 |
| BenchmarkCPUOpenBLASMatMul/float64/n=256/go-workers=1/blas-threads=1 | 1888192 | 22.5 | 3147695 | 42 | 11395072 | 5 |
| BenchmarkCPUOpenBLASMatMul/float64/n=256/go-workers=1/blas-threads=2 | 1533051 | 24.5 | 3147690 | 42 | 10887168 | 5 |
| BenchmarkCPUOpenBLASMatMul/float64/n=256/go-workers=1/blas-threads=4 | 2115048 | 34.5 | 3147680 | 42 | 10362880 | 5 |
| BenchmarkCPUOpenBLASMatMul/float64/n=256/go-workers=2/blas-threads=1 | 1703307 | 14.25 | 3147611 | 43 | 16146432 | 5 |
| BenchmarkCPUOpenBLASMatMul/float64/n=256/go-workers=2/blas-threads=2 | 668020 | 12.29 | 3147449 | 42 | 18784256 | 5 |
| BenchmarkCPUOpenBLASMatMul/float64/n=256/go-workers=2/blas-threads=4 | 663852 | 9.14 | 3147428 | 42 | 19300352 | 5 |
| BenchmarkCPUOpenBLASMatMul/float64/n=256/go-workers=4/blas-threads=1 | 867618 | 2.12 | 3147043 | 41 | 23535616 | 5 |
| BenchmarkCPUOpenBLASMatMul/float64/n=256/go-workers=4/blas-threads=2 | 695200 | 4.53 | 3147225 | 42 | 26689536 | 5 |
| BenchmarkCPUOpenBLASMatMul/float64/n=256/go-workers=4/blas-threads=4 | 652158 | 3.1 | 3147235 | 42 | 27230208 | 5 |
| BenchmarkCPUOpenBLASMatMul/float64/n=32/go-workers=1/blas-threads=1 | 51097 | 8.56 | 49958 | 41 | 5611520 | 5 |
| BenchmarkCPUOpenBLASMatMul/float64/n=32/go-workers=1/blas-threads=2 | 47287 | 11.19 | 49958 | 41 | 5644288 | 5 |
| BenchmarkCPUOpenBLASMatMul/float64/n=32/go-workers=1/blas-threads=4 | 51646 | 4.46 | 49958 | 41 | 5750784 | 5 |
| BenchmarkCPUOpenBLASMatMul/float64/n=32/go-workers=2/blas-threads=1 | 66878 | 8.91 | 49969 | 41 | 6037504 | 5 |
| BenchmarkCPUOpenBLASMatMul/float64/n=32/go-workers=2/blas-threads=2 | 63029 | 8.67 | 49969 | 41 | 5996544 | 5 |
| BenchmarkCPUOpenBLASMatMul/float64/n=32/go-workers=2/blas-threads=4 | 65425 | 7.18 | 49968 | 41 | 5996544 | 5 |
| BenchmarkCPUOpenBLASMatMul/float64/n=32/go-workers=4/blas-threads=1 | 67789 | 4.83 | 49973 | 41 | 6324224 | 5 |
| BenchmarkCPUOpenBLASMatMul/float64/n=32/go-workers=4/blas-threads=2 | 65055 | 6.6 | 49972 | 41 | 6307840 | 5 |
| BenchmarkCPUOpenBLASMatMul/float64/n=32/go-workers=4/blas-threads=4 | 66451 | 5.84 | 49972 | 41 | 6389760 | 5 |

Raw output is in `benchmark.txt`; host metadata is in `environment.txt` and `machine.json`; machine-readable results are in `results.json` (schema `gotorch-benchmark/1`).
