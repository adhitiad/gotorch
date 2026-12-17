# TASK_49 T49.5 — Thread Scheduling and Cache-Aware CPU Execution (Analysis & Plan)

> **Status:** In Progress — audit kode dan rekaman 1T vs N-T selesai (2026-12-17); perubahan scheduling hanya bila didukung pengukuran. T49.5 sudah dibuka gate T48.5 (native CI hijau).
> **Prioritas:** P0
> **Tanggal:** 2026-12-17

## 1. Inventaris scheduling (butir 1)

| Lokasi | Mekanisme | Fakta |
|---|---|---|
| `src/compute/cpu_reference_ops_part3.go` `parallelFor` | Goroutine per chunk + WaitGroup | Worker di-cap `GOMAXPROCS`; `workers==1` inline; cek `ctx.Err()`; tidak ada `recover()` |
| `src/compute/simd_backend_part2.go` `parallelFor` | **Duplikat identik** dari fungsi di atas | Kode sama persis dengan receiver berbeda |
| `src/compute/packed.go` `parallelWorkers` | Heuristik `procs - clamp(procs/4, 2..4)` | Aktif hanya bila `inDim*outDim >= 1<<18` |
| `src/compute/blas_policy.go` `ExecutionPolicy` | Budget `GoWorkers` × `BLASThreads` | `EffectiveBLASThreads = min(BLASThreads, max(1, GOMAXPROCS/GoWorkers))` |
| `src/scheduler/policy.go` | **Duplikat rumus** budget yang sama | Dites paritas `TestPolicyMatchesCompute` |
| `src/scheduler/parallel.go` | Pool worker persisten + `ParallelFor` | Nested call dari worker dieksekusi inline (anti-deadlock); chunk yang sudah submit tetap ditunggu |
| `src/inference/scheduler.go` | Request scheduler terpisah | `batchConcurrency` = **duplikat rumus** `parallelWorkers` |
| Kode produksi | Tidak ada yang memanggil `runtime.GOMAXPROCS(n)` | Hanya tes yang memvariasikan |

## 2. Rekaman 1T vs N-T (butir 5)

**Metode (TASK_12):** Windows AMD64 (AMD Ryzen 5 5600G), Go 1.27.4, `GOEXPERIMENT=simd`, `-benchtime=200ms -count=3 -benchmem`. Medians.

### 2.1 Worker scaling eksplisit (`BenchmarkCPUWorkerScaling`)

| Workload | workers=1 | workers=2 | workers=4 | Verdict |
|---|---:|---:|---:|---|
| elementwise-add f32 Pure Go | ~126.435 ns | ~95.396 ns | ~80.861 ns | **1,56× pada 4 worker** |
| elementwise-add f32 SIMD | ~26.772 ns | ~35.131 ns | ~35.524 ns | **paralel MERUGIKAN (~1,3× lebih lambat)** |
| matmul f32 Pure Go | ~1.226.986 ns | ~660.056 ns | ~530.813 ns | **2,3× pada 4 worker** |

Temuan: kernel SIMD elementwise sudah bandwidth-bound; membagi kerja ke worker tambahan hanya menambah overhead sinkronisasi. Sebaliknya matmul dan Pure Go elementwise mendapat manfaat nyata.

**Ditindaklanjuti:** `simdCPUBackend.runElementwise` menjalankan kernel elemenwise SIMD secara serial berapa pun `workers` backend (oversubscription dicegah), sementara matmul/reduction/conv tetap paralel. Pengukuran ulang `BenchmarkCPUWorkerScaling/elementwise-add/float32/archsimd-cpu` (count=3): sebelum w1 ~26.772 / w4 ~35.524 ns; sesudah w1 ~29.141 / w2 ~28.116 / w4 ~27.365 ns — selisih w4 hilang (dalam noise), allocs turun 15 → 13. Tes compute penuh lulus.

### 2.2 GOMAXPROCS 1T vs 12T pada packed GEMV

| Workload | GOMAXPROCS=1 | GOMAXPROCS=12 | Speedup |
|---|---:|---:|---|
| `BenchmarkPackedMatVecQ4_0` | ~1.453.247 ns | ~387.973 ns | **~3,7×** |
| `BenchmarkPackedMatVecQ6K` | ~8.149.310 ns | ~1.783.169 ns | **~4,6×** |

Packed GEMV diskalakan dengan baik oleh `parallelWorkers` (bounded).

## 3. Analisis cache-aware dan ambang serial (butir 3)

- Ambang serial tersebar: SIMD `simdMinElements=32`, matmul transposed-B MAC ≥262K && k≥128, packed `1<<18`, selector compiler `simdMinOutputElements=32`, `blasMinMatMulWork=32768`, `simdMinMatMulMAC=16.777.216`.
- Profil T49.2 menunjukkan SIMD matmul kontigu kalah di n≤128 dan hanya seri-imbal di f32 n=256; GEMV/decode justru menang 2–2,8×. Artinya ambang/partisi harus berbeda per bentuk, bukan satu angka.
- Belum ada tiling L1/L2 eksplisit di kode Go murni; blok 32 baris matmul reference sudah ada.

### 3.1 Evaluasi empat axis (worker scaling, count=3)

| Axis | Pure Go w1 → w4 | SIMD w1 → w4 | Kesimpulan |
|---|---|---|---|
| GEMM f32 128 | ~1.227 µs → ~531 µs (2,3×) | lebih lambat dari reference s.d. n=128 | ambang selector 16,7M MAC diterapkan |
| GEMV/decode | packed GEMV diskalakan GOMAXPROCS: Q4_0 ~3,7×, Q6_K ~4,6× | SIMD menang 1,5–2,8× | pertahankan |
| Reduction-sum f32 1M | ~789 µs → ~781 µs (tidak berskala) | ~152 µs → ~156 µs (~5,2× vs reference; tidak berskala) | memory-bound; serial dapat diterima |
| Conv2d | ~1.047 µs → ~382 µs (2,7×) | **sebelum fix:** ~516 µs datar (bug); **sesudah fix:** ~541 µs → ~252 µs (2,1×) | lihat di bawah |

**Bug ditemukan dan diperbaiki:** `executeConv2DSIMD`/`simdConv2D*` membuat `&simdCPUBackend{}` baru sehingga `workers` yang dikonfigurasi diabaikan (SIMD conv datar di semua worker). Setelah workers diteruskan, SIMD conv berskala dan mengalahkan reference pada worker setara (~252 µs vs ~382 µs).

Kesimpulan evaluasi: tidak ada perubahan tiling cache-aware yang dibenarkan bukti saat ini. Keputusan per jalur sudah diterapkan di tempat yang terukur: ambang matmul di selector, elemenwise serial, GEMV/reduction/conv tetap paralel. Pola "bandwidth-bound → serial" berlaku untuk elementwise dan reduction; conv/matmul tetap paralel.

### 3.2 Kontrak cancellation/shutdown/panic/concurrency (ditetapkan)

Dokumentasi ada di `cpu_reference_ops_part3.go` dan `simd_backend_part2.go`; tes di `src/compute/parallel_contract_test.go`.

| Aspek | Kontrak |
|---|---|
| Cancellation | Kooperatif: `ctx.Err()` diperiksa sebelum chunk diluncurkan dan di awal worker; error konteks dikembalikan; output parsial wajib dibuang. Tes: `TestParallelForCancellationContract` (ctx batal → fn tidak dijalankan, error `context.Canceled`). |
| Shutdown/join | `parallelFor` menunggu semua worker (`wg.Wait()`) sebelum kembali; tidak ada goroutine yang hidup melewati panggilan. |
| Panic | **Tidak di-recover.** workers==1 inline → panic merambat ke pemanggil (dapat dipulihkan). workers>1 → panic di goroutine worker menghentikan proses. Tes: `TestParallelForPanicContract` (recover inline + subprocess worker) . |
| Konkurensi | Backend tanpa state mutable selain `workers` immutable; execute bersamaan aman bila tiap invokasi punya storage output sendiri (bukti: `TestSIMDConcurrentUse`, `TestT442SIMDConcurrentTypedViews`). |

## 4. Gap analysis

| # | Gap | Bukti | Penutup |
|---|---|---|---|
| S1 | `parallelFor` terduplikasi reference↔SIMD | §1 | Ekstrak helper bersama |
| S2 | Rumus worker terduplikasi (packed, batch, policy) | §1 | Satu sumber rumus + tes paritas |
| S3 | SIMD elementwise justru lebih lambat dengan worker>1 | §2.1 | Jangan paralelkan kernel bandwidth-bound; uji ulang per op |
| S4 | Belum ada deteksi nested parallelism di compute | `parallelFor` compute tidak melihat caller worker | Guard/hint eksplisit atau dokumentasi terukur |
| S5 | Kontrak panic compute tidak terdefinisi | Tidak ada `recover()` di `parallelFor` compute (bandingkan scheduler yang recover) | Putuskan dan uji (panic = bug → crash, atau recover→error) |
| S6 | Dua pool worker terpisah | `src/scheduler` vs `inference.RequestScheduler` | Audit batas kepemilikan; jangan buat pool ketiga |
| S7 | Ambang serial tersebar | §3 | Tabel ambang terdokumentasi + tes konsistensi |

## 5. Rencana penutup (saat implementasi dipilih)

1. Ekstrak `parallelChunks` bersama (S1), satukan rumus budget (S2), perluas `TestPolicyMatchesCompute`.
2. Larang/matikan intra-op parallelism untuk op bandwidth-bound yang terukur merugi (S3) dengan tes.
3. Dokumentasikan dan uji kontrak nested/panic (S4, S5).
4. Tabel ambang (S7) dan tes konsistensi compute↔selector.

---
*T49.5 subtasks status: [x] Audit scheduling/worker/GOMAXPROCS/nested/BLAS ✓ · [x] Rekaman 1T vs N-T ✓ · [x] Gap analysis S1–S7 ✓ · [ ] Implementasi scheduling/cache-aware (hanya bila terukur) · [ ] Kontrak cancellation/shutdown/panic · [ ] Acceptance criteria terpenuhi*
