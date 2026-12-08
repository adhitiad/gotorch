# TASK 5 — T5.0 Compiler, Kernel, Runtime and Dispatch Audit

> **Tanggal audit:** 2026-12-05
> **Branch kerja:** `main` (read-only audit; tidak ada commit/push)
> **Baseline repo:** commit `4e46d74`, `gotorch.Version = "1.0.0"`, `go.mod` `go 1.27.4`
> **Cakupan T5.0:** audit source-based untuk `src/compiler`, `src/compute`, `src/runtime`, `src/scheduler`, `src/memory`, `src/accelerator`, beserta test/benchmark terkait; inventaris IR, schema, pass, placement, memory plan, execution plan, compile cache, kernel dispatch, dan diagnostics; pemisahan graph validation vs executable runtime support; baseline correctness/compilation/execution/memory/benchmark; kendala kompatibilitas API/IR.
> **Batas:** dokumen ini adalah artefak audit internal. Tidak ada perubahan perilaku runtime. Dokumen publik di `docs/public/` belum diubah karena audit ini tidak mengubah kontrak shipped.
> **Catatan:** dokumen ini adalah snapshot sebelum T5.1–T5.11 dikerjakan. Temuan yang kemudian ditutup oleh sub-task berikutnya tetap dipertahankan sebagai riwayat audit.

## 1. Sumber yang diaudit

### 1.1 Dokumen kanonik/publik

| Dokumen | Peran |
| --- | --- |
| `AGENTS.md` | Kontrak repo dan protokol eksekusi task |
| `.agent/rules/*.md` | Aturan engineering wajib (Go style, tensor/memory, compute/concurrency, distributed, testing, security, documentation, git/release) |
| `docs/internal/planning/TASK.md` | Checklist kanonik fase P0–P22 dan status workstream |
| `docs/internal/planning/TASK_5.md` | Workstream TASK_5/T5.0–T5.11 |
| `docs/public/guides/COMPILER.md` | Kontrak publik IR, validasi, pass, fusion, placement, memory plan, cache |
| `docs/public/guides/CORE_CONTRACTS.md` | Kontrak inti lintas paket |
| `docs/public/guides/CPU_COMPUTE.md` | Kontrak CPU compute dan protokol benchmark |
| `docs/public/guides/PERFORMANCE_BASELINES.md` | Metodologi dan baseline performa |
| `docs/public/guides/API_STABILITY.md` | Kebijakan SemVer dan kelas kompatibilitas |
| `docs/public/adr/0009-versioning-and-api-compatibility.md` | Keputusan versioning/API |
| `docs/public/adr/0001-full-framework-cpu-hybrid-distributed-first.md` | Prinsip CPU-first/Pure Go reference |
| `docs/public/adr/0002-pure-go-reference-and-optional-optimized-backends.md` | Pure Go reference vs optimized backend |
| `docs/public/adr/0003-distributed-first-class-but-local-fast-path.md` | Distributed-first, local fast path |

### 1.2 Paket source dan test

| Paket | File source utama | File test/bench utama | Catatan audit |
| --- | --- | --- | --- |
| `src/compiler` | `graph.go`, `graph_construct.go`, `op_registry.go`, `infer.go`, `opt.go`, `passes.go`, `fusion.go`, `placement.go`, `execution.go`, `memory.go`, `cache.go`, `selector.go`, `cpu_executor.go`, `eager.go`, `diagnostics.go`, `trace.go`, `backend.go`, `backend_gpu.go` | 26 file `*_test.go`; termasuk differential, fuzz, security, acceptance, dan `compile_bench_test.go` | Inti audit T5.0; 211 fungsi `Test`/`Benchmark` (26 benchmark). |
| `src/compute` | `backend.go`, `registry.go`, `cpu_reference.go`, `cpu_reference_ops.go`, `cpu_reference_shape.go`, `cpu_registry.go`, `coverage.go`, `simd_backend*.go`, `blas_*.go`, `cpu_features.go`, `tolerance.go` | `backend_test.go`, `cpu_reference_test.go`, `coverage_test.go`, `compute_benchmark_test.go`, test BLAS/SIMD/dispatch/error path | Kernel contract dan dispatch CPU. |
| `src/runtime` | `manager.go` | `manager_test.go`, `manager_race_test.go` | Hanya lifecycle component; tidak terhubung ke compiler. |
| `src/scheduler` | `scheduler.go`, `policy.go`, `parallel.go` | `scheduler_test.go`, `parallel_test.go`, `stress_test.go`, `scheduler_bench_test.go` | Worker pool terbatas; tidak dipakai compiler. |
| `src/memory` | `arena.go`, `pool.go`, `workspace.go`, `errors.go` | `arena_test.go`, `pool_test.go`, `workspace_test.go`, `stress_test.go`, `memory_bench_test.go` | Alokator runtime; tidak terhubung ke memory plan compiler. |
| `src/accelerator` | `adapter.go`, `backend.go`, `capability.go`, `coverage.go`, `device.go`, `operation.go`, `placement.go`, `resource.go`, `selector.go`, `transfer.go` | `accelerator_test.go`, `adapter_test.go`, `backend_test.go`, `contract_test.go`, `coverage_test.go`, `discovery_test.go`, `placement_test.go`, `resource_test.go`, `transfer_test.go` | Kontrak/metadata saja; bukan eksekusi hardware. |

## 2. Baseline verifikasi

Dijalankan dari root repo `E:\code\gotorch` pada Windows AMD64, Go 1.27.4, CPU AMD Ryzen 5 5600G (12 logical processor), `GOAMD64=v1`, `GOEXPERIMENT` unset, `CGO_ENABLED=0`.

| Perintah | Hasil | Catatan |
| --- | --- | --- |
| `go test ./src/compiler/ ./src/compute/ ./src/runtime/ ./src/scheduler/ ./src/memory/ ./src/accelerator/ -count=1` | **PASS** | Semua paket target lulus. |
| `go vet ./src/compiler/ ./src/compute/ ./src/runtime/ ./src/scheduler/ ./src/memory/ ./src/accelerator/` | **PASS** | Tidak ada output. |
| `gofmt -l src/compiler src/compute src/runtime src/scheduler src/memory src/accelerator` | **PASS** | Tidak ada file terdaftar. |
| `go test -race ...` | **NOT RUN (env limitation)** | Host Windows tanpa CGO compiler; CI Linux tetap sumber race. |
| `go test -run '^$' -bench . -benchmem -benchtime=100ms -count=1 ./src/compiler/` | **PASS** | Baseline di §2.1. |
| `go test -run '^$' -bench . -benchmem -benchtime=100ms -count=1 ./src/scheduler/ ./src/memory/` | **PASS** | Baseline di §2.2. |
| `.github/scripts/validate-docs.ps1` (via `powershell`, karena `pwsh` tidak tersedia di host) | **FAIL (pre-existing baseline)** | 74 masalah repo-wide (trailing whitespace, usage page/README yang belum lengkap, penanda planning di dokumen publik). Dokumen audit ini tidak muncul dalam daftar masalah; tidak ada masalah baru dari perubahan T5.0. |

### 2.1 Baseline benchmark compiler

Angka adalah single-run short baseline lokal, bukan klaim performa lintas platform.

| Benchmark | ns/op | B/op | allocs/op | peak-heap-bytes |
| --- | ---: | ---: | ---: | ---: |
| `BenchmarkNewExecutionPlan` | 10217 | 1568 | 25 | 2752512 |
| `BenchmarkInferGraph` | 13146 | 2640 | 61 | 2760704 |
| `BenchmarkAssignInferredOutputs` | 16570 | 2704 | 65 | 2809856 |
| `BenchmarkConstantFold` | 11463 | 160 | 3 | 1744896 |
| `BenchmarkEliminateDeadCode` | 11926 | 64 | 1 | 1515520 |
| `BenchmarkFuseGraph` | 10992 | 96 | 2 | 1835008 |
| `BenchmarkFullCompilePipeline` | 31803 | 6504 | 129 | 3227648 |
| `BenchmarkEagerExecution` | 12648 | 0 | 0 | 884736 |
| `BenchmarkCompiledExecution` | 13287 | 3552 | 31 | 3735552 |
| `BenchmarkOptimizedExecution` | 13211 | 2712 | 24 | 3358720 |
| `BenchmarkCompileTime` | 10552 | 1568 | 25 | 2768896 |
| `BenchmarkFirstRunVsSteadyState` | 13112 | 3552 | 31 | 3784704 |
| `BenchmarkFusionBenefitSmall` | 0.0000272 | 0 | 0 | — (1 nodes-fused) |
| `BenchmarkFusionBenefitLarge` | 0.0006568 | 0 | 0 | — (25 nodes-fused) |
| `BenchmarkFusionOverhead` | 13126 | 2680 | 51 | 2670592 |
| `BenchmarkMemoryBranchAndReuse` | 11820 | 0 | 0 | 958464 |
| `BenchmarkElementwiseCompileExecute` | 13771 | 5440 | 59 | 3661824 |
| `BenchmarkReductionCompileExecute` | 10262 | 2992 | 32 | 3194880 |
| `BenchmarkMatMulCompileExecute` | 11237 | 2992 | 32 | 3162112 |
| `BenchmarkNNCompileExecute` | 20502 | 10264 | 109 | 3604480 |
| `BenchmarkExecutionEngineRun` | 12619 | 3536 | 31 | 3866624 |
| `BenchmarkExecutionEngineColdStart` | 12571 | 3536 | 31 | 3874816 |
| `BenchmarkCompileAndExecute` | 13200 | 5360 | 58 | 3637248 |

Catatan interpretasi (source-based):
- `BenchmarkCompiledExecution`, `BenchmarkOptimizedExecution`, `BenchmarkExecutionEngineRun`, `BenchmarkExecutionEngineColdStart`, `BenchmarkCompileAndExecute`, dan seluruh `*CompileExecute` memakai `benchExecutor` yang tidak melakukan komputasi kernel; yang terukur adalah overhead plan traversal/engine, bukan eksekusi kernel nyata (`compile_bench_test.go:178`).
- `BenchmarkEagerExecution` juga memakai `benchExecutor` dan `runEager` lokal, bukan `RunEager` produksi (`compile_bench_test.go:345`).
- `BenchmarkFusionBenefitSmall`, `BenchmarkFusionBenefitLarge`, dan `BenchmarkMemoryBranchAndReuse` melakukan pekerjaan utama di luar loop; `ns/op` tidak bermakna, hanya metrik `nodes-fused`/`peak-bytes`/`max-allocators` yang dilaporkan (`compile_bench_test.go:516`, `:529`, `:581`).
- Benchmark komputasi kernel nyata berada di `src/compute` (`BenchmarkCPUElementwise`, `BenchmarkCPUMatMulReference`, `BenchmarkCPUComparativeMatMul`, `BenchmarkCPUWorkerScaling`, `BenchmarkCPUModelLevel`).

### 2.2 Baseline benchmark scheduler dan memory

| Benchmark | ns/op | B/op | allocs/op |
| --- | ---: | ---: | ---: |
| `BenchmarkSubmitWait/workers=1` | 12265 | 440 | 8 |
| `BenchmarkSubmitWait/workers=4` | 13356 | 440 | 8 |
| `BenchmarkParallelFor/chunk=64` | 50815 | 30728 | 577 |
| `BenchmarkParallelFor/chunk=256` | 25593 | 7680 | 145 |
| `BenchmarkStats` | 12228 | 0 | 0 |
| `BenchmarkPoolAllocateRelease/size=64` | 12213 | 56 | 2 |
| `BenchmarkPoolAllocateRelease/size=4096` | 12172 | 56 | 2 |
| `BenchmarkArenaAllocateRelease` | 12586 | 112 | 2 |
| `BenchmarkWorkspaceReset` | 11047 | 0 | 0 |

### 2.3 Baseline correctness: differential, acceptance, fuzz, dan security

| Area | Test | Bukti yang diberikan | Batas |
| --- | --- | --- | --- |
| End-to-end compiled CPU | `TestAcceptanceModelCompiledAndExecutedEndToEnd` | MLP `relu(x@w1+b1)@w2` dijalankan lewat `RunCPU` dan `RunEager`, lalu dibandingkan | Satu workload kecil; bukan matrix model. |
| Differential compiled vs eager | `differential_add_relu_test.go`, `differential_chained_test.go`, `differential_constant_test.go`, `differential_matmul_test.go`, `differential_fused_test.go` | Grafik add/relu, chained, constant, matmul, fused | Fokus subset op; bukan semua op/schema. |
| Differential optimized | `TestDifferentialOptimizedVsEagerMatMulRelu`, `TestDifferentialOptimizedVsEagerElementwiseChain`, `TestDifferentialOptimizedPipelineVsEager` | Fusion+optimasi dibandingkan dengan referensi eager | Elementwise chain memakai reference executor test-local, bukan `CPUExecutor`. |
| Semantic equivalence | `semantic_equivalence_test.go` | add_relu, matmul_relu, constant-folded pipeline | Tidak mencakup side-effect ordering. |
| Fuzz/security | `fuzz_test.go`, `graph_fuzz_test.go`, `graph_security_test.go` | Graph construction/lookup/determinism/concurrency, malformed IR | Belum ada fuzzing pada pass/fusion/placement/cache. |
| Memory plan | `memory_test.go`, `memory_ext_test.go` | Live range, reuse, alias constraint, determinism, byte overflow | Tidak ada validasi terhadap runtime memory telemetry. |
| Cache | `cache_test.go`, `plan_diag_cache_test.go` | IR version separation, eviction, concurrent put/get/invalidate, invalidate graph | Tidak ada test collision untuk graph berbeda dengan count sama. |
| Placement | `placement_test.go` | Fallback policy, device requirement, coverage reference, diagnostics | Tidak diuji lewat lowering/eksekusi karena belum terintegrasi. |

## 3. Inventaris komponen compiler

Status klasifikasi: **Supported baseline** = ada implementasi + test lulus + kontrak cukup jelas; **Partial** = ada sebagian, kontrak belum lengkap; **Metadata-only** = deklarasi/kontrak tanpa eksekusi nyata; **Missing** = belum ada.

| Komponen | Lokasi | Status | Bukti test | Gap utama |
| --- | --- | --- | --- | --- |
| Graph IR (node/value/graph identity) | `graph.go` | Supported baseline | `graph_test.go`, `graph_security_test.go`, `fuzz_test.go` | Tidak ada format serialisasi/wire IR; tidak ada fingerprint graph. `Clone()` mempertahankan `GraphID` yang sama. |
| IR version | `graph.go:21` (`IRVersion = 1`) | Supported baseline | `ir_contract_test.go` | Belum ada jalur deserialisasi yang memakai versi ini; aturan bump terdokumentasi di `COMPILER.md`. |
| Operator schema | `op_registry.go` | Partial | `ir_contract_test.go`, `graph_construct_test.go` | `SupportedDTypes`, `SameInputDType`, `SameOutputDTypeAs` dideklarasikan tetapi tidak ditegakkan oleh `validateNodeContract`; hanya `AttrSideEffect` yang divalidasi tipenya; `fused_ops` tidak divalidasi; `AddNode` selalu membuat tepat 1 output sehingga multi-output tidak bisa dibentuk lewat API publik. |
| Shape/dtype inference | `infer.go`, `graph_construct.go` | Partial | `graph_construct_test.go`, `infer_validation_test.go` | Elementwise butuh shape identik (tanpa broadcast); matmul hanya rank-2; placeholder/constant wajib metadata eksplisit; tidak ada symbolic/dynamic shape; layout/stride tidak diinferensi (contiguous assumption). |
| Structural validation | `graph.go` (`Validate`) | Supported baseline | `graph_test.go`, `graph_validation_test.go`, `graph_security_test.go` | Memeriksa nil/duplikat/unknown ref/cycle/overflow; tidak memeriksa data payload (memang by design). |
| Arity/semantic validation | `graph_construct.go` (`ValidateWithArity`, `ValidateSemantics`) | Supported baseline | `graph_construct_test.go`, `infer_validation_test.go` | Kontrak dtype/shape/rank hanya dicek jika metadata sudah diketahui; unknown op permissive pada arity. |
| Constant folding | `opt.go` | Supported baseline | `opt_test.go` | Hanya add/mul/matmul/relu; hanya float32/float64; fused ops tidak difold; arithmetic float64 selalu. |
| CSE | `passes.go` | Supported baseline | `passes_test.go` | Key atribut memakai `fmt %v`; atribut non-deterministik (mis. map) dapat membuat CSE tidak deterministik. |
| DCE | `opt.go` | Supported baseline | `opt_test.go`, `graph_validation_test.go` | Placeholder/value tanpa consumer tidak dibersihkan dari `values`; hanya node dead yang dihapus. |
| Layout propagation | `passes.go` | **Partial / invariant mismatch** | `passes_test.go` | `layoutOptimize` hanya memakai dependency data; node side-effect independen dapat dijadwalkan berbeda dari urutan aslinya, bertentangan dengan komentar "side-effect ordering is preserved". Tidak ada transformasi stride/layout. |
| Pass pipeline | `passes.go` | Partial | `passes_test.go` | Urutan tetap; metadata pass hanya nama; tidak ada precondition/postcondition/invalidated analysis yang terstruktur; tidak ada validasi graph otomatis setelah tiap pass; pass gagal dapat meninggalkan graph setengah berubah (bukan transaksional). |
| Fusion | `fusion.go` | Partial | `fusion_test.go`, `differential_fused_test.go`, `differential_optimized_test.go` | Aturan pair hard-coded; `CanFuse(Add,Mul)` menghasilkan `fused_elementwise_chain` yang **tidak dapat dieksekusi** oleh `CPUExecutor` maupun `RunEager`; differential elementwise chain memakai reference executor test-local, bukan CPU executor produksi. |
| Placement | `placement.go` | Partial, internal | `placement_test.go` | `Place`/`ApplyToExecutionPlan` tidak dipanggil oleh lowering/`RunCPU`; hanya dipakai test. `API_STABILITY.md:75` menyatakan placement ini internal/experimental. |
| Execution plan | `execution.go` | Supported baseline | `execution_test.go`, `lowering_test.go`, `plan_diag_cache_test.go` | `Backend` pada step bersifat advisory: registry compute memilih ulang backend saat dispatch; `maxWorkers` disimpan tetapi engine bawaan serial. |
| Kernel selector | `selector.go` | Partial | `lowering_test.go`, `execution_test.go` | Reference menerima semua op terdaftar tanpa cek dtype konkret; graph `int32 add` dapat lolos planning lalu gagal di dispatch. Klaim SIMD memuat op yang tidak terdaftar di compiler (div/neg/exp/log/sum/mean), sehingga tidak reachable dari graph valid. |
| CPU executor | `cpu_executor.go` | Supported baseline untuk subset | `cpu_executor_test.go`, `acceptance_test.go`, differential tests | Tidak menangani `fused_elementwise_chain`; alokasi output per step tanpa integrasi memory plan; buffer intermediate tidak pernah eksplisit di-release. |
| Eager fallback | `eager.go` | Supported baseline untuk subset | `differential_*_test.go`, `cpu_executor_test.go` | Set op sama dengan CPU executor (minus `fused_elementwise_chain`); fallback tidak menolong op fused tersebut karena eager juga menolak. |
| Execution engine | `execution.go` | Partial | `execution_test.go`, `plan_diag_cache_test.go` | Serial; `maxWorkers` tidak dipakai; pengiriman ke channel `results` tidak memperhatikan `ctx`; semua intermediate disimpan sampai run selesai. |
| Memory plan | `memory.go` | Supported baseline (standalone) | `memory_test.go`, `memory_ext_test.go` | Tidak diintegrasikan ke executor/allocator; `PeakBytes` adalah upper bound live-bytes, bukan telemetry runtime; `AliasViolation` ada tetapi tidak dipakai saat eksekusi. |
| Compile cache | `cache.go` | Partial (standalone) | `cache_test.go`, `memory_ext_test.go`, `plan_diag_cache_test.go` | Tidak diintegrasikan ke lowering; key memakai `GraphID` + count + metadata, bukan fingerprint semantik; `Clone()` mempertahankan `GraphID` dan constant fold mempertahankan jumlah node/value sehingga dua graph berbeda dapat berbagi key; eviction memakai iterasi map (non-deterministik); tidak ada batas jumlah entry; estimasi ukuran kasar. |
| Diagnostics | `diagnostics.go`, `placement.go`, `execution.go` | Supported baseline | `diagnostics_test.go`, `plan_diag_cache_test.go`, `placement_test.go` | Data-safe; `Registry.Explain` ada tetapi tidak dipakai `CPUExecutor`; explain-dispatch per step yang benar-benar dieksekusi belum ada. |
| Symbolic capture | `trace.go` | Supported baseline | `trace_test.go` | Hanya op yang didukung tracer; single-threaded; tanpa serialisasi graph. |

## 4. Operator coverage: graph validation vs executable support

### 4.1 Operator compiler terdaftar

`op_registry.go` mendaftarkan 13 `OpType`: `placeholder`, `constant`, `add`, `mul`, `matmul`, `relu`, `output`, `fused_add_relu`, `fused_matmul_relu`, `fused_add_add`, `fused_mul_add`, `fused_mul_mul`, `fused_elementwise_chain`.

### 4.2 Matriks validasi vs eksekusi

| Operator | Schema/inference | `ValidateSemantics` | CPU executor | Eager fallback | Bukti |
| --- | --- | --- | --- | --- | --- |
| `placeholder` | Ya | Ya | Passthrough | Passthrough | `op_registry.go`, `cpu_executor.go:107`, `eager.go:91` |
| `constant` | Ya | Ya | Constant/passthrough | Constant | `cpu_executor.go:105`, `eager.go:99` |
| `add` | Ya | Ya | Ya (compute) | Ya | `cpu_executor.go:109`, `eager.go:123` |
| `mul` | Ya | Ya | Ya (compute) | Ya | Sama |
| `matmul` | Ya (rank-2) | Ya | Ya (compute) | Ya | Sama |
| `relu` | Ya | Ya | Ya (compute) | Ya | Sama |
| `output` | Ya | Ya | Passthrough | Passthrough | `cpu_executor.go:107`, `eager.go:117` |
| `fused_add_relu` | Ya | Ya | Ya (dekomposisi) | Ya | `cpu_executor.go:111`, `eager.go:125` |
| `fused_matmul_relu` | Ya | Ya | Ya (dekomposisi) | Ya | `cpu_executor.go:115`, `eager.go:127` |
| `fused_add_add` | Ya | Ya | Ya (dekomposisi) | Ya | `cpu_executor.go:113`, `eager.go:129` |
| `fused_mul_add` | Ya | Ya | Ya (dekomposisi) | Ya | Sama |
| `fused_mul_mul` | Ya | Ya | Ya (dekomposisi) | Ya | Sama |
| `fused_elementwise_chain` | Ya | Ya | **Tidak** | **Tidak** | `fusion.go:300` menghasilkannya; `cpu_executor.go:104-123` dan `eager.go:90-133` tidak punya case; differential test memakai reference executor lokal (`differential_test.go:136`). |

**Kesimpulan:** ada operator yang lolos validasi graph dan dihasilkan oleh pass fusion, tetapi tidak punya jalur eksekusi CPU. Ini adalah gap T5.4/T5.5 yang konkret, bukan klaim teoretis.

### 4.3 Op compute yang tidak reachable dari graph compiler

`CPUExecutor` dan eager memiliki fallback `isComputeOp` untuk `sub`, `div`, `neg`, `exp`, `log`, `sum`, `mean`, tetapi op tersebut tidak terdaftar di `op_registry.go`, sehingga `ValidateSemantics`/`NewExecutionPlan` menolak graph yang memuatnya. Fallback tersebut tidak reachable untuk graph valid saat ini.

### 4.4 Compute backend coverage

| Backend | Dukungan nyata di source | Deklarasi coverage | Bukti |
| --- | --- | --- | --- |
| Pure Go reference | 28 op: add/sub/mul/div/neg/exp/log/relu/abs/sqrt/sigmoid/tanh/gt/lt/eq/max/min/sum/mean/sum_axes/mean_axes/matmul/concat/stack/split/where/gather/scatter; float16/bfloat16/float32/float64; input strided, output contiguous | 28 op × 4 dtype contiguous = `CoverageCPUReference` | `cpu_reference.go`, `coverage.go` |
| SIMD (opt-in `GOEXPERIMENT=simd`) | `Supports` menerima add/sub/mul/div, neg/relu/exp/log, sum/mean, matmul; contiguous; float32/float64; ambang 32 elemen | Hanya add/sub/mul `CoverageCPUExperimental` | `simd_backend.go`, `coverage.go` |
| OpenBLAS (opt-in `gotorch_blas`) | matmul rank-2 float32/float64; staging; thread budget | matmul float32/float64 `CoverageCPUExperimental` | `blas_backend_openblas.go`, `blas_policy.go`, `coverage.go` |

Catatan: coverage matrix adalah metadata, bukan bukti eksekusi; deklarasi SIMD lebih sempit daripada `Supports` nyata, sedangkan `KernelSelector` compiler mengklaim op SIMD yang tidak terdaftar di graph IR.

## 5. Klasifikasi dukungan

| Status | Arti | Contoh |
| --- | --- | --- |
| **Supported baseline** | Implementasi + test paket lulus + kontrak cukup jelas | Graph IR/validasi; inference statis untuk op terdaftar; constant fold/CSE/DCE; execution plan serial; memory plan standalone; compile cache standalone; CPU reference compute; runtime lifecycle manager; scheduler worker pool; accelerator contracts. |
| **Experimental/opt-in** | Ada jalur, dibatasi build tag/runtime/coverage | SIMD compile-time opt-in; OpenBLAS tag + library path; accelerator TPU/NPU/GPU reference contracts (`API_STABILITY.md`). |
| **Partial** | Ada sebagian, belum memenuhi kontrak TASK_5 | Schema enforcement; pass manager; fusion executability; kernel selection vs dispatch; executor parallelism; memory-plan integration; cache identity/eviction; placement integration. |
| **Reference-only/metadata-only** | Deklarasi/kontrak tanpa eksekusi nyata | Accelerator coverage/placement; compiler `Place`; GPU backend kind tanpa build tag; SIMD claims untuk op yang tidak terdaftar. |
| **Missing/declared gap** | Belum ada | Graph IR serialization/fingerprint; symbolic shapes; pass metadata/transactions; parallel executor; workspace/arena integration; runtime session integration; autotuning; profiling end-to-end compiled vs eager; semantic cache key. |

## 6. Temuan utama per sub-task TASK_5

| Sub-task | Temuan audit | Bukti |
| --- | --- | --- |
| T5.1 Typed IR/schema | IR typed dan tervalidasi, tetapi schema field dtype/attr belum ditegakkan; multi-output tidak bisa dibentuk; tidak ada fingerprint/dump deterministik; tidak ada serialisasi. | `op_registry.go`, `graph_construct.go`, `graph.go` |
| T5.2 Shape/dtype/layout | Inference statis terbatas pada elementwise exact-shape, rank-2 matmul, pass-through; tidak ada broadcast, symbolic dim, atau layout/stride transform. | `infer.go`, `COMPILER.md` |
| T5.3 Pass manager | Urutan deterministik, tetapi tanpa metadata pass terstruktur, tanpa validasi pasca-pass otomatis, tanpa transaksi; layout pass dapat melanggar urutan side-effect yang didokumentasikan. | `passes.go`, `layoutOptimize` |
| T5.4 Fusion/kernel groups | Pair fusion hard-coded; `fused_elementwise_chain` tidak executable; tidak ada fusion group/boundary model umum; benchmark "fusion benefit" tidak mengukur eksekusi. | `fusion.go`, `cpu_executor.go`, `compile_bench_test.go` |
| T5.5 Kernel contract/lowering/selection | Lowering memilih backend berdasarkan op/dtype/layout/device, tetapi tidak membuktikan invocation konkret dapat dieksekusi; reference selector tidak memeriksa dtype compute; plan backend advisory terhadap registry dispatch. | `selector.go`, `execution.go`, `registry.go` |
| T5.6 CPU kernel specialization | Reference adalah oracle; SIMD/BLAS opt-in dengan capability check; belum ada shape-aware selection atau bukti end-to-end cost di compiler. | `compute/*`, `PERFORMANCE_BASELINES.md` |
| T5.7 Execution planner | Serial baseline; `maxWorkers` tidak dipakai; tidak ada parallel scheduling, critical path, atau explain plan dengan alasan fallback per step. | `execution.go` |
| T5.8 Memory planner | Live-range dan slot reuse diuji; tidak terintegrasi ke eksekusi; peak bytes tidak divalidasi terhadap telemetry; tidak ada budget/failure behavior runtime. | `memory.go`, `cpu_executor.go` |
| T5.9 Compile cache/autotuning | Cache standalone; key non-semantik dan berpotensi collision; eviction non-deterministik; tidak ada autotuning. | `cache.go`, `graph.go:Clone` |
| T5.10 Runtime integration/profiling | Compiler tidak memakai `src/runtime`, `src/scheduler`, atau `src/memory`; profiling hanya per-step durasi tanpa kategori compile/dispatch/queue/kernel/transfer; benchmark banyak yang traversal-only. | `execution.go`, `compile_bench_test.go` |
| T5.11 Compatibility/release | `IRVersion` ada; `COMPILER.md` mendokumentasikan batas contiguous/rank-2; `CORE_CONTRACTS.md` fusion list tertinggal dari kode (belum mencakup Add+Mul dan MatMul+Relu); placement compiler dinyatakan internal. | `COMPILER.md`, `CORE_CONTRACTS.md:200`, `API_STABILITY.md:75` |

## 7. Kendala kompatibilitas API/IR

- **IRVersion:** `compiler.IRVersion = 1`; bump wajib untuk perubahan semantics operator/identity/serialisasi (`COMPILER.md`). Tidak ada format serialisasi on-disk saat ini, sehingga kompatibilitas IR masih in-memory.
- **Public API:** exported compiler identifiers yang didokumentasikan di `COMPILER.md` masuk public surface SemVer (`API_STABILITY.md`). Menambah op/schema additive; menghapus/mengubah arity, dtype, shape, atau identity adalah breaking.
- **Placement compiler:** `compiler.Place` yang mengonsumsi `accelerator` registrations dinyatakan internal/experimental, bukan kontrak publik (`API_STABILITY.md:75`).
- **Accelerator:** seluruh surface `src/accelerator`/`gpu`/`tpu`/`npu` berstatus Experimental; build-tag behavior adalah bagian kontrak; status coverage bukan jaminan eksekusi.
- **Cache key:** `CompileCacheKey` adalah exported struct; mengubah field atau format string key adalah perubahan kontrak yang harus diklasifikasikan.
- **Memory plan/Execution plan:** `ValuePlan`/`ValueInfo`/`ExecutionStep` adalah exported; perubahan field/semantik harus mengikuti aturan breaking.
- **SemVer saat ini:** `gotorch.Version = "1.0.0"`; perubahan breaking memerlukan major dan module path `/vN` per ADR-0009/API_STABILITY.

## 8. Keterbatasan audit

- Audit ini source-based; tidak menyimpulkan implementasi hanya dari interface atau coverage declaration.
- Race test tidak dijalankan lokal karena keterbatasan CGO di Windows; CI Linux tetap sumber bukti race.
- Benchmark adalah baseline lokal short-run; tidak dipakai sebagai klaim performa lintas platform.
- Audit tidak mengubah perilaku runtime dan tidak memperbaiki gap yang ditemukan; setiap perbaikan harus masuk sub-task T5.x dengan test/acceptance sendiri.
- Hardware accelerator hanya diaudit pada tingkat kontrak; tidak ada eksekusi hardware yang diklaim.

## 9. Rekomendasi eksekusi berikutnya

1. **T5.1:** tegakkan schema field yang saat ini dekoratif; tambahkan fingerprint graph deterministik tanpa payload; putuskan dukungan multi-output sebelum menambah op baru.
2. **T5.3:** tambahkan metadata pass (precondition/postcondition/invariant), validasi graph otomatis di boundary, dan perbaiki urutan side-effect pada layout pass.
3. **T5.4/T5.5:** tutup gap `fused_elementwise_chain` (implementasi kernel atau jangan hasilkan sampai executable); buat selector memvalidasi invocation konkret terhadap capability compute.
4. **T5.7/T5.8:** integrasikan scheduler/memory plan ke executor dengan batas worker, rilis buffer, dan explain plan.
5. **T5.9:** ganti cache key berbasis `GraphID` dengan fingerprint semantik; buat eviction deterministik dan batasi entry.
6. **T5.10:** hubungkan lifecycle `src/runtime`, profiling kategori, dan benchmark yang benar-benar mengeksekusi kernel.
7. **T5.11:** selaraskan `CORE_CONTRACTS.md`/`COMPILER.md` dengan aturan fusion dan coverage nyata sebelum mempublikasikan klaim baru.
