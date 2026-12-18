# TASK_49 T49.13 — Shape/Dtype-Aware Kernel Selection and Memory Planning (Audit & Plan)

> **Status:** In Progress — audit read-only selesai; D1 (CPU-feature eligibility dalam seleksi plan) sudah diimplementasikan dengan tes; D2/D3 (alasan seleksi terstruktur + specialization key) **direvert** pada rollback sesi sebelumnya dan belum diimplementasi; D4, D5, D6, D7 belum. T49.13 adalah P1, tidak menunggu gate T48.5.
> **Prioritas:** P1
> **Tanggal:** 2026-12-17 (implementasi D1: 2026-12-17)

## 1. Kernel selection yang SUDAH ada (`src/compiler/selector.go`)

| Mekanisme | Fakta terverifikasi |
|---|---|
| Dua mode seleksi | `Select` (representative, tanpa shape konkret — coverage saja) dan `selectForInvocation` (shape output + input konkret saat planning) |
| Sumber kebenaran | `kernelCoverageMatrix = compute.DefaultCPUCoverage()` (`kernel_contract.go:16`) — lookup per op×dtype×layout×backend, **bukan** flag nama belaka |
| Gerbang SIMD | Coverage ≥ Experimental **dan** (bila shape diketahui) `outputNumel ≥ 32` (`simdMinOutputElements`, mencerminkan `simdMinElements` compute) |
| Gerbang BLAS | Coverage ≥ Experimental, rank-2 saja, dan pekerjaan `M·N·K ≥ 32768` FMA (`blasMinMatMulWork`, heuristik konservatif terdokumentasi di kode) |
| Reference | Coverage `CoverageCPUReference` + graph markers (placeholder/constant/output) sebagai passthrough |
| Device | Non-CPU hanya GPU path bertag; device nol diperlakukan CPU (kompatibilitas) |
| Revalidasi runtime | Dispatch aktual tetap memvalidasi shape/storage konkret (`selectBackend` hanya klaim plan; `ExecuteWithBackendPreference` mencoba kind terpilih dulu lalu backend lain yang benar-benar `Supports`) |

Tes yang sudah ada: `TestKernelSelector`, `TestKernelSelectorIsOpAware`, `TestPlanSelectionShapeAwareSIMDFallback`, `TestBLASSelectionRequiresMatMulWork`, `TestLowerGraphCachedIdentityFollowsSelector`.

### 1.1 Dua nuansa yang wajib dinyatakan jujur

1. **Urutan preferensi default adalah Reference → SIMD → BLAS.** Dengan preferensi default, `selectBackend` selalu mengembalikan pilihan pertama yang supported — yaitu Reference untuk op yang punya coverage reference. Seleksi "shape-aware" hanya hidup bila pemanggil memberi preferensi lain; klaim "selector memilih kernel optimal secara default" adalah **salah**.
2. **Selector membaca CPU features runtime (D1 selesai).** `KernelSelector` menangkap snapshot `compute.DetectCPUFeatures()` pada konstruktor dan menerapkannya sebagai gerbang eligibility SIMD: amd64 butuh `Initialized && AVX2`, arm64 butuh `Initialized && ASIMD`. Bila fitur dasar tidak tersedia, SIMD ditolak meski coverage statik menyatakan dukungannya, dan jatuh ke Reference. `PlanExplanation.FallbackReason` (`execution_part2.go:195-204`) hanya menjelaskan selisih *preferensi plan vs backend plan*, **bukan** fallback runtime yang sebenarnya terjadi.

## 2. Diagnostics yang sudah ada (butir 2 — sebagian besar terpenuhi)

| Field | Lokasi | Isi |
|---|---|---|
| Backend terpilih per step | `StepExplanation.Backend` | Kind per langkah |
| Alasan fallback plan | `StepExplanation.FallbackReason` | "preferred backend X not eligible … fell back to Y" (level plan) |
| Workspace per step | `StepExplanation.WorkspaceBytes` | Dari `Metadata.WorkspaceBytes` |
| Identitas spesialisasi | `CompileCacheKey` + `CompileCacheOptions` (`cache_identity.go`): fingerprint graf, pipeline fingerprint (`name@version` ter-hash), `CompilerVersion`, `IRVersion`, precision policy, backend preference, maxWorkers, opsi IncludeConstants | Kunci cache semantik deterministik; data input dinamis tidak pernah jadi identitas (kecuali IncludeConstants eksplisit) |

Yang **belum** diekspos: *alasan* pemilihan per step dalam bentuk terstruktur (coverage-match vs shape-gate vs work-gate yang mana yang menentukan), dan specialization key sebagai field tersendiri di diagnostics plan (saat ini hanya di dalam cache key).

## 3. Memory planning yang SUDAH ada (butir 3 — fondasi kuat)

| Mekanisme | Fakta |
|---|---|
| `MemoryPlan` lifetime-based | `newMemoryPlan` menghitung live range per value; slot boleh direuse **hanya** bila live range disjoint **dan** producer baru bergantung secara transitif pada konsumen terakhir slot (`TestMemoryPlanReuseRequiresTransitiveDependency`, `TestBughuntMemoryPlanReuseRespectsAllConsumers`) |
| Alias safety | `AliasConstraint` (termasuk externally-owned placeholder) dan graph-output **tidak pernah** berbagi slot; `AliasViolation()` memeriksa pelanggaran; deterministik (`TestMemoryPlanAllocatorDeterministic`) |
| Budget | `NewMemoryPlanWithBudget`: peak melebihi budget ditolak (`TestMemoryPlanBudgetRejectsOverPeak`); `PeakBytes`/`TotalBytes`/`MaxAllocators` terekspos |
| Konkuren | `TestConcurrentExecutionsSharePlanSafely`; executor memegang slot templates via pool session, handle lease adalah retain independen; `Close` pool terminal melepas template tanpa membunuh handle yang sudah diserahkan |
| Workspace | `WithMaxWorkspaceBytes(limit)` menolak step yang workspace rencananya melebihi batas **sebelum dispatch** |

## 4. Dynamic shape & specialization cache (butir 4)

| Aspek | Keadaan |
|---|---|
| Dynamic shape | **Ditolak di konstruksi graf** (`graph.go:285`: dimensi dinamis/negatif → `ErrInvalidArgument` "dynamic shape not supported"); tes `TestDynamicShapeRejected`, `TestSemanticCacheExcludesDynamicData`. Penolakan ini sudah eksplisit — yang belum ada adalah dokumen perilaku (reject vs fallback) per jalur |
| Batas cache | `CompileCache` dibatasi `maxBytes` + `maxEntries` (evictOldest berurutan insert) — **tetapi nilai 0 berarti tanpa batas** di kedua dimensi (`cache.go:146-147`). Cache yang dibuat dengan 0/negatif tidak pernah berevakuasi |
| Invalidasi | Per key/graph/fingerprint/backend (`Invalidate*`) + identitas memuat versi compiler/pass/IR, sehingga perubahan perilaku compiler tidak pernah cocok dengan plan lama |

## 5. Gap analysis (butir 1–5, acceptance)

| # | Gap | Bukti | Penutup |
|---|---|---|---|
| D1 | **CPU features tidak masuk seleksi plan** | §1.1 butir 2: selector hanya coverage statik | **SELESAI**: `KernelSelector` menangkap `compute.DetectCPUFeatures()` pada konstruktor dan menerapkannya sebagai gerbang eligibility SIMD (amd64: Initialized+AVX2; arm64: ASIMD). Tes di `src/compiler/selector_cpu_features_test.go`: `TestKernelSelectorCPUFeaturesPopulated`, `TestKernelSelectorCPUFeaturesSIMGating`. |
| D2 | **Alasan seleksi tidak terstruktur** | **SELESAI (2026-12-18):** `SelectionReason` (kode tertutup) di `ExecutionStep`/`StepExplanation`, diisi dari gate pemenang (`supportsWithReason`); tes `TestPlanExplainSelectionReason`. | Tambahkan reason terstruktur terbatas (enum/string tertutup) ke StepExplanation; pertahankan bounded (tanpa tensor data) |
| D3 | **Specialization key tidak terekspos di diagnostics plan** | **SELESAI (2026-12-18):** `PlanExplanation.SpecializationKey` dari builder identitas cache semantik yang sama (tanpa GraphID/tensor data), dipertahankan saat remap cache; tes `TestPlanExplainSpecializationKey`, `TestSpecializationKeySurvivesCacheRemap`. | Ekspos fingerprint/key string plan di penjelasan plan (data-safe) |
| D4 | **Cache 0 = unbounded** | **SELESAI (2026-12-18):** `NewCompileCache(<=0)` memakai `DefaultCompileCacheMaxBytes` (64 MiB) dan `DefaultCompileCacheMaxEntries` (1024); tak terbatas hanya lewat `NewUnboundedCompileCache()` eksplisit (dipakai tes). Call site tes diperbarui; `TestNewCompileCacheNonPositiveUsesDocumentedDefaults` dan `TestCompileCacheUnboundedExplicitRetainsAll` mengunci perilaku; catatan migrasi di `COMPILER.md`. | Default aman: konstruktor tanpa batas eksplisit harus menolak 0 atau memakai batas default terdokumentasi. Perubahan ini mengubah perilaku — wajib tes + catatan migrasi |
| D5 | **Retention slot templates belum terbukti bounded** | **SELESAI (2026-12-18):** `TestSlotTemplatePoolRetentionIsBounded` membuktikan retensi dibatasi `budgetBytes` (acquire melebihi budget ditolak tanpa error dan jatuh ke alokasi segar), `stats()` tidak pernah melebihi budget, dan `close()` melepas seluruh template (0 byte, closed). Mode tak terbatas hanya bila budget 0 diminta eksplisit dan tetap dilepas saat close. | Buktikan dengan tes/metrik: jumlah template tertahan setelah N sesi selesai; batasi bila tak terbatas |
| D6 | **Dokumen dynamic-shape belum ada** | **SELESAI (2026-12-18):** `COMPILER.md` menambahkan section "Dynamic shapes: compiler statik vs bucketed execution" — graf compiler statik wajib (`graph.go` menolak dimensi dinamis/negatif, `reshape -1` ditolak, tanpa tipe simbolik), spesialisasi per shape, gagal eksplisit tanpa substitusi; bucketing nncompile (ADR-0022) dinyatakan sebagai mekanisme terpisah: graph statik yang sama dipakai ulang untuk semua `KVLength` yang muat bucket dengan `KVCapacity` padded + mask input, **bukan** dynamic-shape compiler. | Satu halaman perilaku: graf compiler = statik wajib; nncompile bucketing dinyatakan sebagai mekanisme terpisah, bukan dynamic shape compiler |
| D7 | Tes tabrakan cache | **SELESAI (2026-12-18):** `cache_collision_test.go` — `TestCompileCacheKeyDistinguishesNearIdenticalGraphs` (op berbeda, urutan node berbeda, shape berbeda ⇒ kunci berbeda) dan `TestCompileCacheNeverServesPlanForDifferentGraph` (shape berubah ⇒ plan berbeda dengan metadata shape benar; graf yang tidak pernah di-Put ⇒ miss). | Tambah tes collision + changing dimensions (plan lama tidak pernah dipakai untuk shape berbeda) |

## 6. Acceptance checklist (tetap terbuka)

- [ ] Dispatch dan memory plan deterministik dan observable — **sebagian besar terpenuhi** (deterministik terbukti; D1 CPU-feature eligibility sudah diterapkan; D2/D3 direvert dan belum diimplementasi; D4–D7 belum).
- [ ] Penolakan/fallback dynamic-shape terdokumentasi — perilaku ada, dokumen belum (D6).
- [ ] Tidak ada retensi spesialisasi/workspace tak terbatas — **belum terpenuhi** bila cache dibuat dengan batas 0 (D4) dan belum terbukti untuk slot templates (D5).

---
## 7. Progress implementasi (2026-12-17)

### 7.1 D1 — CPU-feature eligibility dalam seleksi plan (selesai)

- `src/compiler/selector.go`: `KernelSelector` sekarang menangkap `compute.DetectCPUFeatures()` pada konstruktor (`cpuFeatures` field). Metode `simdFeaturesAvailable()` melaporkan apakah CPU host memiliki instruksi dasar (amd64: AVX2; arm64: ASIMD). SIMD hanya layak bila fitur tersedia, coverage statik memenuhi, dan (bila shape diketahui) output memenuhi ambang `simdMinOutputElements`.
- `supportsWithReason()` untuk `BackendSIMD` memanggil `simdFeaturesAvailable()` sebelum melanjutkan ke cek coverage/shape-gate.
- Tes: `src/compiler/selector_cpu_features_test.go` — `TestKernelSelectorCPUFeaturesPopulated` (snapshot architecture terisi), `TestKernelSelectorCPUFeaturesSIMGating` (amd64 tanpa AVX2 → Reference; amd64 dengan AVX2 → SIMD; arm64 dengan ASIMD → SIMD; arm64 tanpa ASIMD → Reference).
- `src/compiler/selector.go` dan `src/compiler/selector_cpu_features_test.go`: `gofmt` bersih, `go vet` lulus, `go test ./src/compiler/` lulus.

### 7.2 Sisa (belum diimplementasi)

- D2 (alasan seleksi terstruktur per step) — **direvert**, belum diimplementasi.
- D3 (specialization key terekspos di diagnostics plan) — **direvert**, belum diimplementasi.
- D4 (default cache 0 = unlimited — perubahan perilaku, butuh catatan migrasi).
- D5 (retensi slot template).
- D6 (dokumen dynamic-shape).
- D7 (tes collision cache).

---

*T49.13 status: [x] Audit selector + gerbang shape/work · [x] Audit memory planning & alias safety · [x] Audit cache identity/bounds · [x] Gap analysis D1–D7 · [x] CPU-feature eligibility (D1) · [ ] Reason terstruktur (D2) · [ ] Specialization key di diagnostics (D3) · [ ] Default cache bounded (D4) · [ ] Dokumen dynamic-shape (D6) · [ ] Tes collision cache (D7) · [ ] Acceptance terpenuhi*
