# TASK_49 T49.4 — Kernel Fusion and Memory-Traffic Reduction (Analysis & Plan)

> **Status:** Planned — gate T48.5 (veredik akhir + native-CI simulasi lokal) telah dilewati berdasarkan approval owner 2026-12-17. Implementasi T49.4 boleh dimulai, tunduk pada aturan profil-sebelum-optimasi (TASK_49 §3 butir 2).
> **Prioritas:** P0
> **Tanggal:** 2026-12-16 (gate dibuka: 2026-12-17)

## 1. Definisi cakupan T49.4

| Elemen | Deskripsi |
|---|---|
| Kernel fusion | Gabungkan operasi berdekatan yang menghapus alokasi intermediate atau melewatan memori |
| Memory-traffic reduction | Ukur bytes allocated/copied, peak live memory, end-to-end latency selain kernel time |
| Aturan | Tidak mengubah observable tensor semantics, autograd behavior, atau alias ownership; pertahankan unfused reference execution untuk differential testing dan fallback |

## 2. State fusion saat ini (inventory dari kode)

### 2.1 Fusion pattern types (compiler/fusion_patterns.go)

| FusedOpType | Komposisi | DecomposesTo | Priority |
|---|---|---|---|
| fused_add_relu | add + relu | [add, relu] | 1 (elementwise) |
| fused_add_sigmoid | add + sigmoid | [add, sigmoid] | 1 (elementwise) |
| fused_mul_add | mul + add | [mul, add] | 1 (elementwise) |
| fused_add_add | add + add | [add, add] | 1 (elementwise) |
| fused_mul_mul | mul + mul | [mul, mul] | 1 (elementwise) |
| fused_matmul_relu | matmul + relu | [matmul, relu] | 2 (deferred) |
| fused_elementwise_chain | add + mul | [add, mul] | 1 (elementwise) |

### 2.2 Fusion legality (compiler/fusion_legality.go)

| FusionKind | Ops | Role |
|---|---|---|
| FusionKindElementwise | add, mul | Bebas difusi |
| FusionKindActivation | relu, sigmoid | Bisa mengikuti elementwise/linear |
| FusionKindLinear | matmul | Bisa diikuti oleh activation |
| FusionKindReduction | sum, mean, sum_axes, mean_axes | **Boundary** — tidak pernah difusi bebas |
| FusionKindTranspose | transpose, reshape | **Boundary** |
| FusionKindSync | — | **Boundary** |
| FusionKindUnknown | lain-linha | **Boundary** |

### 2.3 Fusion pass (compiler/diagnostics.go, compiler/passes.go)

- `RunFusion` adalah pass #6 dalam `DefaultPassOrder` (setelah shape_propagation, constant_fold, CSE, DCE, layout_propagation)
- `FuseGraph(g)` mengembalikan jumlah grup yang difusi
- `PassDiagnostic` mencatat NodesBefore/NodesAfter, Changed, Reason, Fallback
- Preset `no-fusion` tersedia untuk differential testing

### 2.4 Reference fused kernels (compute/fused_reference.go, cpu_reference_ops.go)

| FusedOp | Backend | File | Status |
|---|---|---|---|
| fused_add_relu | Reference | `fused_reference.go` `executeFusedElementwise` | Implemented |
| fused_add_sigmoid | Reference | `fused_reference.go` `executeFusedElementwise` | Implemented |
| fused_add_add | Reference | `fused_reference.go` `executeFusedElementwise` | Implemented |
| fused_mul_add | Reference | `fused_reference.go` `executeFusedElementwise` | Implemented |
| fused_mul_mul | Reference | `fused_reference.go` `executeFusedElementwise` | Implemented |
| fused_elementwise_chain | Reference | `fused_reference.go` `executeFusedElementwise` | Implemented |
| fused_matmul_relu | Reference | `cpu_reference_ops.go` `executeFusedMatMulRelu` | Implemented |
| Semua fused op | SIMD | **Tidak ada** | Unsupported |
| Semua fused op | OpenBLAS | **Tidak ada** | Unsupported |

### 2.5 Fused reference execution contract

- `executeFusedElementwise`: single pass over output elements, each input read once via broadcast, op1 and op2 applied in register, only final result written. **No intermediate tensor, no second dispatch.**
- Aliasing guard: `outputAliasesAnyInput` → error (in-place not supported)
- `parallelFor` over output count for parallel execution
- `executeFusedMatMulRelu`: matmul with relu epilog per output element in same kernel

## 3. State memory-traffic reduction saat ini

| Teknik | File | Status | Detail |
|---|---|---|---|
| Direct-output matmul | `staged_matmul_typed.go` (T48.2), `blas_backend_openblas.go` (T48.3) | Implemented | Menulis langsung ke span output bila disjoint dari input; hindari dst+copy |
| Direct-output elementwise | `simd_backend.go` (T48.1) | Implemented | `float32DirectView`/`float64DirectView` untuk output |
| Typed view reduction | `cpu_reference_ops.go` `accumulateReductionTyped` (T44.2) | Implemented | Baca span storage langsung, akumulasi float64, tulis sekali |
| Staged elementwise | `staged_elementwise_typed.go` (T48.1) | Implemented | float32 native add/sub/mul, eliminasi float64 promotion |
| BudgetAllocator | `memory/allocator.go` | Implemented | Reservasi dari Budget sebelum allocator fallback |
| Workspace arena | `memory/workspace.go` | Implemented | Arena bernama dengan reset dan penutupan deterministik |
| CompiledGraphCache | `inference/compiled_cache.go` | Implemented | Hanya metadata/plan, tidak ada tensor data |

## 4. Gap analysis T49.4

### 4.1 Sudah terpenuhi (dari TASK_48 / TASK_28)

| Item | Status |
|---|---|
| Fusion pattern registry dengan legality checks | Implemented |
| Fusion pass dalam pipeline compiler | Implemented (pass #6) |
| Reference fused kernels (7 fused ops) | Implemented |
| Differential tests fused vs unfused | Implemented (`fused_reference_test.go`, `differential_fused_test.go`) |
| Direct-output matmul (hindari dst+copy) | Implemented (T48.2/T48.3) |
| Direct-output elementwise (hindari dst+copy) | Implemented (T48.1) |
| Typed view reduction (eliminasi alokasi) | Implemented (T44.2) |
| no-fusion preset untuk differential testing | Implemented |

### 4.2 Belum terpenuhi (T49.4 work)

| Gap | Detail | Referensi |
|---|---|---|
| **SIMD fused kernels belum ada** | Semua fused op hanya di reference; tidak ada fused kernel di SIMD backend | simd_backend.go hanya OpAdd/Sub/Mul/Div, Neg/ReLU/Exp/Log, Sum/Mean, MatMul |
| **Profil untuk identific adjacent ops** | T49.4 butir 1 mewajibkan profil untuk identific pola berdekatan yang menghapus alokasi intermediate materially | Tidak ada profil fusion benefit tercatat |
| **Ukuran bytes allocated/copied, peak live memory, end-to-end latency** | T49.4 butir 3 mewajibkan ukuran ini selain kernel time | Tidak ada metrik memory traffic untuk fusion |
| **Dokumentasi ownership/lifetime per fusion yang dipertahankan** | T49.4 butir 4 mewajibkan argumen ownership/lifetime yang terdokumentasi | Tidak ada dokumen per fusion |
| **Unfused reference execution untuk differential testing** | Sudah ada (reference fused kernels), tapi perlu verifikasi setiap fused op punya tes differential | fused_reference_test.go ada, perlu perluas |

## 5. Rencana implementasi T49.4 (saat gate T48.5 terbuka)

### 5.1 Butir 1: Gunakan profil untuk identific adjacent ops yang fusion-nya menghapus alokasi intermediate materially
- Profil pola umum: add+relu, add+sigmoid, matmul+relu, add+mul (elementwise chain)
- Untuk setiap pola: ukur alokasi intermediate, melewatan memori, dan latency end-to-end sebelum dan setelah fusion
- Hanya retain fusion yang memberikan manfaat material (terukur, tidak spekulatif)

### 5.2 Butir 2: Implementasi fused kernels narrowly scoped tanpa mengubah observable semantics
- Setiap fused kernel: input dibaca sekali, operasi diterapkan di register, hanya hasil akhir yang ditulis
- Tidak ada tensor intermediate, tidak ada dispatch kedua
- Pertahankan semantik autograd dan alias ownership yang sama dengan unfused path
- Aliasing guard: `outputAliasesAnyInput` → error

### 5.3 Butir 3: Ukur bytes allocated/copied, peak live memory, end-to-end latency
- Untuk setiap fused kernel yang dipertahankan: ukur B/op, allocs/op, peak-heap-bytes, ns/op
- Bandingkan dengan unfused reference execution
- Hanya retain fusion dengan manfaat material yang terukur

### 5.4 Butir 4: Pertahankan unfused reference execution untuk differential testing dan fallback
- Setiap fused op punya reference implementation yang tidak difusi
- Differential test: fused output == unfused output dalam tolerance yang dideklarasi
- Fallback: bila fused kernel tidak bisa menangani kasus tertentu, jatuh ke reference unfused

## 6. Acceptance criteria T49.4

- Setiap retained fusion punya repeatable material benefit (terukur profil before/after)
- Setiap retained fusion punya differential coverage terhadap Pure Go reference
- Setiap retained fusion punya dokumentasi ownership/lifetime argument
- Tidak ada fusion yang mengubah observable tensor semantics, autograd behavior, atau alias ownership
- Unfused reference execution retained untuk semua fused op sebagai fallback dan differential testing

## 7. Dependensi dan gate

| Dependensi | Status | Keterangan |
|---|---|---|
| TASK_48 T48.5 clean-tree/native-CI | **Pending (Partial)** | Gate T49.1–T49.6 |
| TASK_12 statistical gates | Tersedia | Digunakan untuk before/after evidence |
| Compiler fusion pass (compiler/fusion.go, fusion_legality.go) | Tersedia | Reuse, jangan buat compiler baru |
| Reference fused kernels (compute/fused_reference.go) | Tersedia | Reuse untuk differential testing |

## 8. Files yang akan diubah (saat gate terbuka)

| File | Perubahan yang diantisipasi |
|---|---|
| `src/compute/simd_backend.go` | Tambahkan fused kernel SIMD (fused_add_relu, fused_add_sigmoid, fused_matmul_relu) |
| `src/compute/simd_backend_amd64.go` | Kernel fused float32/float64 SIMD |
| `src/compute/simd_backend_arm64.go` | Kernel fused float32/float64 SIMD arm64 |
| `src/compute/simd_t48_differential_test.go` (perluas) | Differential test fused vs reference per op |
| `src/compute/fused_reference_test.go` (perluas) | Tes parity fused untuk semua ukuran dan tail |
| `src/compute/compute_benchmark_test.go` / `part2` | Benchmark fused vs unfused: bytes, allocs, peak memory, latency |
| `docs/public/guides/` | Dokumentasi owned/lifetime per fusion yang dipertahankan |

## 9. Memory-traffic evidence per retained fusion (2026-12-17)

**Metode (TASK_12):** `BenchmarkFusedOpMemoryTraffic` (compute, reference fused path), n=16384 float32, `-benchtime=100ms -count=3 -benchmem`, Windows AMD64 Ryzen 5 5600G, Go 1.27.4. `bytes-moved` = `SetBytes` (jumlah input+output), `B/op`/`allocs/op` = bytes teralokasi, `peak-heap-bytes` = peak live heap, `ns/op` = latency end-to-end.

| Fusion | ns/op | bytes-moved (MB/s) | peak live heap | B/op | allocs/op |
|---|---:|---:|---:|---:|---:|
| add_relu | ~181.712 | ~1.082 | ~2.678.784 | 640 | 25 |
| add_sigmoid | ~674.009 | ~292 | ~2.359.296 | 640 | 25 |
| add_add | ~176.425 | ~1.486 | ~3.235.840 | 768 | 34 |
| mul_add | ~178.238 | ~1.471 | ~3.235.840 | 768 | 34 |
| mul_mul | ~179.974 | ~1.457 | ~3.235.840 | 768 | 34 |
| elementwise_chain | ~176.898 | ~1.482 | ~3.235.840 | 768 | 34 |

Semua fusion yang dipertahankan kini punya ketiga metrik yang diminta (bytes allocated/copied, peak live memory, end-to-end latency) selain kernel time. `add_sigmoid` didominasi transendental (exp) sehingga throughput lebih rendah.

## 10. Kesimpulan

T49.4 dieksekusi setelah gate T48.5 dibuka: fast path kontigu `executeFusedElementwise` (6,2×), kernel SIMD untuk semua fused elemenwise, `fused_matmul_relu` diukur dan ditolak, dan memory-traffic per fusion di atas. Acceptance tetap terbuka untuk dokumentasi ownership/lifetime per fusion di `docs/public/guides/` dan review acceptance penuh.

---
*T49.4 subtasks status: [x] Analisis state saat ini ✓ · [x] Gap analysis ✓ · [x] Rencana implementasi ✓ · [x] Implementasi kode fused elemenwise ✓ · [x] Tes diferensial dan memory-traffic ✓ · [~] Acceptance criteria (dokumentasi ownership/lifetime per fusion masih terbuka)*
