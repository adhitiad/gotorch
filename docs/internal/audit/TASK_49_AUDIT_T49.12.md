# TASK_49 T49.12 — Compiler Graph Optimization and Operator Fusion (Audit & Plan)

> **Status:** In Progress — audit read-only selesai; pass/optimasi baru belum diimplementasikan. T49.12 adalah P1 dan tidak menunggu gate T48.5.
> **Prioritas:** P1 (setelah P0 T49.7–T49.11)
> **Tanggal:** 2026-12-17
> **Aturan keras:** extend IR/lowering yang ada — dilarang compiler paralel dan bypass senyap terhadap semantik eager/reference.

## 1. Pipeline pass yang SUDAH ada (butir 1–2: fondasi lengkap)

`DefaultPassOrder` (`passes.go:76-83`), ditegakkan oleh batasan `RunsBefore/RunsAfter` di metadata (`pass_defaults.go`), bukan urutan slice semata:

| # | Pass | Group | Preconditions kunci | Invariants kunci | Implementasi |
|---|---|---|---|---|---|
| 1 | `shape_propagation` | Analysis | Graph valid struktural | Struktur tidak berubah; commit metadata atomik saat gagal | `RunShapePropagation` |
| 2 | `constant_fold` | Simplification | `ValidateWithArity` lolos; input foldable konstan; shape diketahui | Side-effect + output marker **tidak pernah** difold; aritmetika float64 IEEE-754 | `opt.go` (`ConstantFold`, fixpoint berbatas) |
| 3 | `common_subexpression_elimination` | Simplification | dtype/shape output diketahui | Node side-effect tidak pernah dieliminasi | `RunCommonSubexpressionElimination` |
| 4 | `dead_code_elimination` | Simplification | Graph valid struktural | Node output + side-effect adalah live roots | `opt_part2.go` (`EliminateDeadCode`) |
| 5 | `layout_propagation` | Layout | `ValidateWithArity` lolos; kontrak contiguous | Set node/value/edge **tidak berubah** (hanya urutan) | `RunLayoutPropagation` |
| 6 | `fusion` | Fusion | `ValidateWithArity` lolos; fused op terdaftar | Side-effect tidak pernah difusi; aturan legalitas ditegakkan | `fusion.go`, `fusion_patterns.go`, `fusion_legality*.go` |

Kontrak pipeline yang sudah kuat dan wajib dipertahankan:

- **Transaksional:** `RunPipeline` mengambil snapshot sebelum pass pertama; kegagalan pass mana pun (error pass **atau** validasi pasca-pass) me-restore graph pemanggil utuh (`passes.go:103-129`). Snapshot gagal = gagal sebelum mutasi apa pun.
- **Deterministik + data-safe:** setiap pass deterministik, mengembalikan `PassDiagnostic` tanpa data tensor, menolak graph nil.
- **Fixpoint berbatas:** fold/fusion memakai `defaultFixpointBound` (jumlah node awal + 1 scan konfirmasi) — tidak ada loop tak hingga.
- **Preset debug:** `default`, `analysis-only`, `no-fusion`, `reference` (tanpa pass) — fondasi differential testing sudah ada di API.
- **Registry pass** instance-based dengan metadata (pre/postconditions, invariants, analyses required/invalidated); registry bawaan singleton read-only setelah dibangun.

### 1.1 Fusion yang sudah ada

| Aspek | Keadaan |
|---|---|
| Pattern | 7 fused op: add_relu, add_sigmoid, mul_add, add_add, mul_mul, matmul_relu (prioritas deferred), elementwise_chain (`fusion_patterns.go`) |
| Legalitas | `FusionKind` membatasi: Reduction/Transpose/Sync/Unknown adalah **boundary**; layout non-contiguous ditolak; shape rule per pattern (`FusionShapeElementwise`, `FusionShapeMatMulRank2`, `FusionShapePassthrough`) |
| Prioritas seleksi | Elementwise (1) sebelum matmul+relu (2); unspecified dinormalisasi ke 100 |
| Eksekusi | Fused op dipetakan ke kernel compute `OpFused*` (reference; lihat audit T49.4 untuk state SIMD-nya) |

Kesimpulan butir 2: **tidak ada pass dari daftar T49.12 (DCE, constant folding, CSE, layout propagation, fusion) yang belum terimplementasi.** Pekerjaan T49.12 yang sesungguhnya adalah atribusi manfaat per pass dan penutupan jalur compiled yang terbukti lebih lambat (§3), bukan menambah pass keenam/ketujuh.

## 2. Lowering, fallback, cache, dan pengukuran yang sudah ada

| Aspek | Mekanisme | File |
|---|---|---|
| Lowering | `LowerGraph`/`NewExecutionPlan` → `ExecutionPlan` (steps, values, workers); `PlanExplanation` memuat selected backend per step + `FallbackReason` per step + critical path | `execution.go`, `execution_part2.go:151-209` |
| Fallback eksplisit | `RunCPUWithEagerFallback` hanya fallback pada error kelas compile tertentu (`ErrUnsupportedOperation`/`ErrUnsupportedBackend`); error lain diteruskan; flag `usedFallback` dikembalikan ke pemanggil | `eager.go:317-348` |
| Compile cache | `CompileCache` berbatas byte+entry, key=fingerprint; hit/miss/evict/invalidate per graph/backend/fingerprint | `cache.go`, `cache_identity.go`, `fingerprint.go` |
| Autotune | Kandidat terbatas dengan warm-up + pengukuran (`Autotuner.Tune`) | `autotune.go` |
| Memory planning | Slot reuse + template pool per session; workspace budget per invocation (`WithMaxWorkspaceBytes`) | `memory*.go`, `cpu_executor_slots*.go`, `slot_template_pool.go` |
| Parallel execution | Eksekusi paralel antar-step yang independen | `parallel_execution.go` |
| Profil sesi | Compile time, cache behavior, steady-state terpisah sebagian | `session_profile.go`, `session_metrics.go` |

Benchmark yang sudah ada dan relevan: `BenchmarkFullCompilePipeline`, `BenchmarkNewExecutionPlan`, `BenchmarkExecutionEngineColdStart` vs `...Run`, `BenchmarkCompileTime`, `BenchmarkFirstRunVsSteadyState`, `BenchmarkFusionBenefitSmall/Large`, `BenchmarkFused*Execution` vs `BenchmarkUnfused*Execution` berpasangan, `BenchmarkCompileCache`, `BenchmarkSessionCorpusCompile/RunSteadyState`.

Tes differential yang sudah ada: `differential_test.go`, `differential_add_relu_test.go`, `differential_chained_test.go`, `differential_constant_test.go`, `differential_fused_test.go`, `differential_matmul_test.go`, `differential_optimized_test.go` — pola graph-level vs eager sudah tersedia.

## 3. Gap analysis (butir 3–5 + acceptance)

Fakta yang menahan acceptance hari ini (KNOWN_LIMITATIONS, jalur `src/nncompile` CompiledDecoderSession TASK_33): pada host tercatat, compiled path **~2× lebih lambat steady-state prefill (fixture kecil), ~4.5× (lebih besar), ~2.5× per bucketed decode step** dibanding eager, dengan paritas terpaku pada eager untuk fixture sintetik. Pass lengkap ≠ manfaat ujung-ke-ujung.

| # | Gap | Detail | Penutup |
|---|---|---|---|
| C1 | **Atribusi manfaat per pass belum ada pada workload terdeklarasi** | Benchmark fused vs unfused ada per pola kecil, tetapi tidak ada tabel "pass X memberi manfaat Y pada workload Z" untuk acceptance T49.12. Tanpa itu, retensi pass adalah spekulasi (melanggar TASK_49 §3 butir 2) | Tabel atribusi: untuk tiap pass, workload terdeklarasi minimal satu, before/after end-to-end (bukan hanya waktu pass). Pass tanpa manfaat material pada semua workload terdeklarasi → kandidat disable-by-default **melalui preset**, bukan dihapus diam-diam |
| C2 | **Compile time / cache / plan size / steady-state belum dilaporkan sebagai satu record per workload** | Metriknya ada di benchmark terpisah (`CompileTime`, `FirstRunVsSteadyState`, cache stats, `PlanExplanation`), belum satu seri | Satu seri pengukuran per workload terdeklarasi dengan empat angka itu terpisah |
| C3 | **Jalur compiled decoder lebih lambat dari eager** | Lihat fakta di atas; penyebab per pass (fusion overhead? executor slot? layout?) belum diatribusikan | Diagnosa C1 pada workload decoder yang sama; perbaikan hanya pada penyebab terbukti. Selama belum, dokumentasikan sebagai Partial — jangan klaim compiler lebih cepat |
| C4 | Eligibility rules tersebar | **SELESAI (2026-12-18):** `pass_eligibility_test.go` mempin (a) setiap pass terdaftar mendeklarasikan preconditions + invariants dan metadatanya valid, (b) batas fallback: hanya `ErrUnsupportedOperation`/`ErrUnsupportedBackend` (termasuk terbungkus) yang fallback ke eager; error lain (invalid argument/shape/overflow/state/dtype, context) gagal jelas, nil bukan fallback, (c) kumpulan pass per preset: default 6, analysis-only 1, no-fusion 5, reference 0. | Tabel eligibility per pass + per jenis kegagalan compile (fallback-ke-eager vs gagal-jelas) sebagai dokumen/test; perilaku kode tidak diubah tanpa tes |
| C5 | Autograd boundary | Pass pipeline beroperasi pada graph inferensi; batas terhadap tape/autograd dinyatakan di fusion legality (side-effect) tetapi belum ada tes "graf dengan kebutuhan backward tidak difusi/dilipat secara senyap" sebagai satu kasus terdeklarasi | Tes boundary eksplisit: graf yang seharusnya tetap eager tidak berubah semantik observable-nya |
| C6 | Plan size tidak bounded secara terlihat | `CompileCache` dibatasi byte/entry, tetapi ukuran plan hasil lowering per se tidak dilaporkan/dibatasi di record | Laporkan plan size (steps + bytes cache entry) di seri C2; batas hanya ditambahkan bila data menuntut |

## 3b. Seri pengukuran C2/C6 (2026-12-18)

**Metode:** `go test ./src/compiler -run='^$' -bench=... -benchtime=200ms -count=1 -benchmem`, Windows AMD64 Ryzen 5 5600G, Go 1.27.4. Empat angka dilaporkan terpisah, bukan satu skor:

| Metrik | Nilai terukur |
|---|---|
| Compile time (`BenchmarkFullCompilePipeline`) | ~70.192 ns/op, 32.891 B/op, 588 allocs/op |
| Compile time (`BenchmarkCompileTime`) | ~15.538 ns/op |
| Plan lowering (`BenchmarkNewExecutionPlan`) | ~17.874–19.468 ns/op (median ~17,9 µs) |
| Plan size (metrik baru, C6) | **4 plan-steps**, **256 plan-bytes-est** untuk graf benchmark |
| Cache (`BenchmarkCompileCache`) | n=16: miss ~445.659 ns vs hit ~206.974 ns (**~2,15×**); n=64: miss ~1.319.954 ns vs hit ~652.872 ns (**~2,02×**) |
| Steady-state (`BenchmarkFirstRunVsSteadyState`) | ~13.054 ns/op |

Cache hit memberi ~2× pada compile, dan plan size kini terlihat (C6) tanpa menambah batas baru karena belum ada data yang menuntut batas.

## 3c-a. Atribusi struktural per pass (C1, deterministik)

`TestPassAttributionIsolatesEachPass` (`src/compiler/pass_attribution_test.go`) membangun satu graf terdeklarasi yang melatih kelima pass dan menjalankan pipeline default vs satu pass dinonaktifkan:

| Pass | Bukti bila diaktifkan | Bukti bila dinonaktifkan |
|---|---|---|
| `constant_fold` | menambah nilai konstanta hasil lipat | tidak ada konstanta baru |
| `common_subexpression_elimination` | graf akhir berbeda dari tanpa CSE | dump graf sama bila CSE dimatikan |
| `dead_code_elimination` | tidak ada `mul` mati | `mul` mati bertahan |
| `fusion` | ada node `fused_*` | tidak ada node fused |

Catatan jujur: jumlah node akhir **tidak monoton** antar konfigurasi (CSE dapat mengubah pola fusion di hilir), sehingga atribusi memakai efek spesifik per pass, bukan asumsi "selalu lebih sedikit node".

## 3b-b. Diagnosa C3 (compiled decoder lebih lambat) dan perbaikan terukur

**Diagnosis via pprof** `BenchmarkCompiledEncoderBlockSteadyState` (sebelum perbaikan): 30,9% kumulatif di `executeBatchedMatMul` (jalur generik per elemen: `readFloatAt`/`directAt` 23,5%), `executeReshape` 10,3%, `executeTranspose` 5,9%, atomik 8,8%. Jadi penyebabnya adalah kernel per-elemen pada jalur eksekusi compiled, bukan overhead pass compiler.

**Perbaikan 1 (batched matmul terstage, `cpu_reference_ops.go`):** A dan B per batch dibaca sekali ke buffer kontigu (sebelumnya B dibaca ulang untuk setiap baris×k), lalu loop akumulasi yang sama. Bit-identik (urutan k tidak berubah), divalidasi `batched_matmul_conformance_test.go`.
- `BenchmarkCPUReferenceBatchedMatMul` batch=8 n=64: ~69,6 ms → ~4,50 ms (**~15,5×**).
- Compiled encoder block: ~7,12 ms → ~5,19 ms (1,37×).

**Perbaikan 2 (reshape kontigu = salinan byte, `shape_reference.go`):** reshape tidak mengubah elemen; bila input dan output kontigu, satu salinan byte mentah bit-identik untuk dtype sama, menggantikan decode/encode per elemen.
- Compiled encoder block: ~5,19 ms → ~4,11 ms (1,26× lagi; **kumulatif 1,73×** dari 7,12 ms).

**Perbaikan 3 (span storage sekali per operand di staging batched):** `directAt`/`writeFloatAt` per elemen digantikan indeks span relatif yang diambil sekali per operand; jalur `ReadAt`/`WriteAt` tetap sebagai fallback bila storage tidak mendukung akses langsung.
- `BenchmarkCPUReferenceBatchedMatMul` batch=8 n=64: ~4,50 ms → ~1,32 ms (kumulatif **~53×** dari 69,6 ms).
- Compiled encoder block (count=5): median ~3,68 ms vs eager ~2,50 ms.

**Status C3:** masih terbuka tetapi membaik: compiled 7,12 ms → ~3,68 ms (**~1,94× lebih cepat**), masih ~1,47× lebih lambat dari eager. Tidak ada klaim compiler lebih cepat.

**Investigasi sisa biaya (2026-12-18):**
- Paralel vs serial (`BenchmarkCompiledEncoderBlockParallelVsSerial`, MaxWorkers=4): parallel median ~4,71 ms vs serial ~5,18 ms (berisik 4,10–5,33) → **tidak ada bukti paralel merugikan**; atomics tidak terbukti menjadi penyebab yang layak diubah.
- GC: compiled mengalokasi **lebih sedikit** daripada eager (2,6 MB/op, 5.167 allocs vs 6,1 MB/op, 3.254 allocs) namun tetap lebih lambat → sisa gap bukan tekanan GC, melainkan overhead per-step eksekusi (setiap step plan punya biaya dispatch/validasi sendiri) dan kernel transposed-B.
- Tidak ada perubahan default yang diambil dari data ini (aturan materialitas); C3 tetap Partial dan terdokumentasi.

## 3c. Atribusi fusion C1 (awal, tidak konklusif)

`BenchmarkFusedAddReluExecution` vs `BenchmarkUnfusedAddReluExecution` (count=3, host ini) memberi median fused ~246.714 ns vs unfused ~166.735 ns pada run ini, sedangkan run sebelumnya (setelah fast path T49.4) menunjukkan keduanya seri (~265 vs ~273 µs). Variabilitas host terlalu besar untuk menyimpulkan manfaat material; tidak ada pass yang dinonaktifkan tanpa data yang lebih bersih. Bytes-moved tetap konsisten: fused 196.608 vs unfused 327.680 (fusion mengurangi lalu lintas memori ~40%) meskipun waktu belum konsisten lebih cepat.

## 4. Yang TIDAK dikerjakan T49.12

- Compiler/IR kedua, atau pass baru tanpa atribusi C1.
- Optimization yang mengandalkan dynamic shapes — lowering mensyaratkan shape statik; dynamic-shape adalah ranah T49.13 dan harus reject/fallback terlihat.
- Klaim kecepatan compiled dari benchmark pola kecil (fused add+relu) untuk workload model.

## 5. Acceptance checklist (tetap terbuka)

- [ ] Setiap pass: tes correctness + eligibility eksplisit + manfaat end-to-end terukur pada ≥1 workload terdeklarasi — tes correctness sebagian besar ada; manfaat per pass (C1) belum terpenuhi.
- [ ] Graf tak didukung tetap fallback eksplisit atau gagal jelas — **sebagian besar terpenuhi** (`RunCPUWithEagerFallback` + `FallbackReason`); tabel eligibility tunggal (C4) belum ada.
- [ ] Compile time, cache, plan size, steady-state terlacak terpisah — metrik ada, seri tunggalnya belum (C2).

---
*T49.12 status: [x] Audit pipeline 6 pass + kontrak transaksional · [x] Audit lowering/fallback/cache · [x] Gap analysis C1–C6 · [x~] Atribusi manfaat per pass (C1 struktural; timing tidak konklusif) · [x] Seri compile/cache/plan/steady-state (C2/C6) · [x~] Diagnosa compiled decoder (C3: 7,12→4,11 ms, masih 1,65× lebih lambat dari eager) · [x] Tabel eligibility (C4) · [ ] Acceptance terpenuhi*
