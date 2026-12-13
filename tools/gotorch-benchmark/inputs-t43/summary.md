# Reproducible performance baseline

## Environment

```text
collected_utc=2026-12-13T07:30:06.5936139Z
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
git_head=6aede8091fe5f6e823da8142e30ece44aadad513
git_dirty=true
```

## Results

| Benchmark | ns/op (median) | ns/op CV% | B/op (median) | allocs/op (median) | peak-heap-bytes (median) | Samples |
|---|---:|---:|---:|---:|---:|---:|
| BenchmarkArenaAllocateRelease | 12114 | 1.94 | 112 | 2 | 3637248 | 5 |
| BenchmarkBatchConstruction | 12346 | 1.6 | 560 | 3 | 3186688 | 5 |
| BenchmarkCPUElementwise/purego-reference/add/float32/contiguous/n=65536 | 903112 | 0.48 | 640 | 28 | 6406144 | 5 |
| BenchmarkCPUElementwisePeakMemory | 899421 | 0.44 | 640 | 28 | 4153344 | 5 |
| BenchmarkCPUMatMulReference/float32/contiguous/n=64 | 245985 | 10.04 | 115088 | 22 | 5521408 | 5 |
| BenchmarkCPUMatMulReference/float32/contiguous/n=8 | 13588 | 2.98 | 3984 | 22 | 4759552 | 5 |
| BenchmarkCPUModelLevel/mlp-small/batch=1/mixed | 54808 | 4.76 | 62256 | 128 | 6250496 | 5 |
| BenchmarkCPUWorkerScaling/elementwise-add/float32/purego-reference/workers=1 | 898285 | 0.2 | 640 | 28 | 6242304 | 5 |
| BenchmarkCPUWorkerScaling/elementwise-add/float32/purego-reference/workers=4 | 270912 | 1.03 | 972 | 36 | 6496256 | 5 |
| BenchmarkCPUWorkerScaling/matmul/float32/purego-reference/workers=1 | 1295129 | 0.29 | 426384 | 22 | 6717440 | 5 |
| BenchmarkCPUWorkerScaling/matmul/float32/purego-reference/workers=4 | 687617 | 10.42 | 525030 | 33 | 6987776 | 5 |
| BenchmarkExecutionEngineColdStart | 15852 | 4.54 | 6528 | 45 | 4472832 | 5 |
| BenchmarkFullCompilePipeline | 87823 | 5.2 | 32745 | 582 | 4341760 | 5 |
| BenchmarkNewExecutionPlan | 21885 | 11.54 | 8272 | 98 | 4341760 | 5 |
| BenchmarkParallelFor/chunk=256 | 142161 | 2.49 | 8768 | 162 | 3948544 | 5 |
| BenchmarkPoolAllocateRelease/size=4096 | 12141 | 2.42 | 56 | 2 | 2383872 | 5 |
| BenchmarkQuantizedMatMul | 491194 | 3.08 | 76536 | 41 | 4530176 | 5 |
| BenchmarkQuantizeInt8PerTensor | 107328 | 7.03 | 123336 | 27 | 4710400 | 5 |
| BenchmarkSubmitWait/workers=4 | 21640 | 2.37 | 504 | 9 | 2686976 | 5 |
| BenchmarkTensorCopy | 39478 | 6.08 | 131674 | 24 | 5251072 | 5 |

Raw output is in `benchmark.txt`; host metadata is in `environment.txt` and `machine.json`; machine-readable results are in `results.json` (schema `gotorch-benchmark/1`).
