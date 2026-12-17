# TASK_49 T49.4 — Kernel Fusion and Memory-Traffic Reduction (Analysis & Plan)

> **Status:** Planned — GATED. TASK_49 §5 butir 2: CPU performance changes T49.1–T49.6 harus menunggu clean TASK_48 T48.5 decision. T48.5 saat ini Partial pada add, relu, reduction-sum, matmul-64, KV decode, full-forward. Dokumen ini adalah read-only analisis dan rencana; tidak ada perubahan kode.
> **Prioritas:** P0
> **Tanggal:** 2026-12-16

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

## 9. Read-only conclusion

T49.4 analisis lengkap. Implementasi kode **tidak boleh dimulai** sampai TASK_48 T48.5 clean-tree/native-CI decision diterima. Pekerjaan utama saat gate terbuka: (1) profil untuk identific adjacent ops yang fusion-nya menghapus alokasi, (2) implementasi fused kernel SIMD narrowly scoped, (3) ukur memory traffic (bytes allocated/copied, peak live memory, end-to-end latency), (4) pertahankan unfused reference untuk differential testing dan fallback, (5) dokumentasi ownership/lifetime per fusion.

---
*T49.4 subtasks status: [ ] Analisis state saat ini ✓ · [ ] Gap analysis ✓ · [ ] Rencana implementasi ✓ · [ ] Implementasi kode (GATED menunggu T48.5) · [ ] Tes diferensial dan memory-traffic · [ ] Acceptance criteria terpenuhi*
