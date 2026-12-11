# Reproducible performance baseline

## Environment

```text
collected_utc=2026-12-11T16:30:49.9031793Z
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
filter=Benchmark(CPUElementwise|CPUMatMulReference|CPUModelLevel|CPUWorkerScaling|PoolAllocateRelease|ArenaAllocateRelease|SubmitWait|ParallelFor|NewExecutionPlan|FullCompilePipeline|BatchConstruction|QuantizeInt8PerTensor|QuantizedMatMul|TensorCopy|ExecutionEngineColdStart|CPUElementwisePeakMemory)
name_filter=^Benchmark(ArenaAllocateRelease|PoolAllocateRelease/size=4096|CPUElementwise/(purego-reference|archsimd-cpu)/add/float32/contiguous/n=65536|CPUMatMulReference/float32/contiguous/n=(8|64)|SubmitWait/workers=4|ParallelFor/chunk=256|NewExecutionPlan|FullCompilePipeline|BatchConstruction|QuantizeInt8PerTensor|QuantizedMatMul|TensorCopy|ExecutionEngineColdStart|CPUElementwisePeakMemory|CPUModelLevel/mlp-small/batch=1/mixed|CPUWorkerScaling/(elementwise-add|matmul)/float32/(purego-reference|archsimd-cpu)/workers=(1|4))$
benchtime=200ms
count=5
build_tags=
go_flags=
openblas_library=
packages=./src/compute,./src/memory,./src/scheduler,./src/tensor,./src/compiler,./src/data,./src/quantization
gomaxprocs_env=unset-runtime-default
git_head=c58eaf0ee96d311a7adf9307b838e996fe70c021
git_dirty=true
```

## Results

| Benchmark | ns/op (median) | ns/op CV% | B/op (median) | allocs/op (median) | peak-heap-bytes (median) | Samples |
|---|---:|---:|---:|---:|---:|---:|
| BenchmarkArenaAllocateRelease | 12518 | 2.23 | 112 | 2 | 3670016 | 5 |
| BenchmarkBatchConstruction | 12306 | 2.28 | 560 | 3 | 3186688 | 5 |
| BenchmarkCPUElementwise/purego-reference/add/float32/contiguous/n=65536 | 895456 | 0.34 | 640 | 28 | 6381568 | 5 |
| BenchmarkCPUElementwisePeakMemory | 896053 | 0.08 | 640 | 28 | 4153344 | 5 |
| BenchmarkCPUMatMulReference/float32/contiguous/n=64 | 263937 | 3.25 | 115088 | 22 | 5414912 | 5 |
| BenchmarkCPUMatMulReference/float32/contiguous/n=8 | 14712 | 2.16 | 3984 | 22 | 4751360 | 5 |
| BenchmarkCPUModelLevel/mlp-small/batch=1/mixed | 58283 | 3.25 | 62256 | 128 | 6242304 | 5 |
| BenchmarkCPUWorkerScaling/elementwise-add/float32/purego-reference/workers=1 | 895566 | 0.11 | 640 | 28 | 6275072 | 5 |
| BenchmarkCPUWorkerScaling/elementwise-add/float32/purego-reference/workers=4 | 271563 | 1.59 | 981 | 36 | 6488064 | 5 |
| BenchmarkCPUWorkerScaling/matmul/float32/purego-reference/workers=1 | 1313964 | 0.77 | 426384 | 22 | 6791168 | 5 |
| BenchmarkCPUWorkerScaling/matmul/float32/purego-reference/workers=4 | 581183 | 7.91 | 525018 | 33 | 7192576 | 5 |
| BenchmarkExecutionEngineColdStart | 17478 | 6.75 | 6528 | 45 | 4505600 | 5 |
| BenchmarkFullCompilePipeline | 106541 | 5.2 | 53389 | 759 | 4448256 | 5 |
| BenchmarkNewExecutionPlan | 21052 | 8.06 | 8272 | 98 | 4341760 | 5 |
| BenchmarkParallelFor/chunk=256 | 26723 | 1.85 | 7680 | 145 | 3866624 | 5 |
| BenchmarkPoolAllocateRelease/size=4096 | 11996 | 1.64 | 56 | 2 | 2416640 | 5 |
| BenchmarkQuantizedMatMul | 474105 | 3.16 | 76536 | 41 | 4546560 | 5 |
| BenchmarkQuantizeInt8PerTensor | 88318 | 2.03 | 123336 | 27 | 4743168 | 5 |
| BenchmarkSubmitWait/workers=4 | 12352 | 1.4 | 440 | 8 | 2654208 | 5 |
| BenchmarkTensorCopy | 39286 | 6.31 | 131674 | 24 | 5283840 | 5 |

Raw output is in `benchmark.txt`; host metadata is in `environment.txt` and `machine.json`; machine-readable results are in `results.json` (schema `gotorch-benchmark/1`).
