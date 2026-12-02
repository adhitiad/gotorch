# TASK 2 — Complete GoTorch Implementation & Production Readiness

> **Status:** Planned  
> **Target:** `adhitiad/gotorch`  
> **Execution branch:** `adhitiad_gpt`  
> **Baseline:** `v1.0.0`  
> **Scope:** Menuntaskan seluruh area yang saat ini masih berupa fondasi, eksperimental, reference implementation, opsional, atau belum terbukti. Dokumen ini adalah spesifikasi pekerjaan; status implemented hanya boleh diberikan setelah kode, pengujian, benchmark, dan CI memenuhi kriteria penerimaan.

---

## 1. Tujuan

Menjadikan seluruh subsistem GoTorch benar-benar terimplementasi, terintegrasi, terukur, dan dapat dipakai secara konsisten. Tidak cukup hanya memiliki package, interface, adapter, mock, reference kernel, atau dokumentasi.

Hasil akhir yang dituju:

- Core tensor, autograd, neural network, optimizer, training, inference, dan runtime tervalidasi secara numerik dan fungsional.
- CPU menjadi backend produksi dengan implementasi Pure Go, SIMD, serta OpenBLAS yang dapat dipilih dan dibandingkan.
- Compiler memiliki pipeline nyata dari graph capture sampai execution plan, bukan sekadar kontrak.
- Distributed computing mampu menjalankan workload lintas proses dan node dengan komunikasi, collective, fault handling, dan observability.
- GPU memiliki backend yang mengeksekusi kernel pada perangkat keras nyata. Reference/host-memory kernel tetap dipertahankan hanya sebagai backend pengujian.
- TPU/NPU memiliki adapter yang dapat mendeteksi dan mengeksekusi workload pada perangkat yang benar-benar didukung; perangkat yang belum tersedia harus dinyatakan unsupported, bukan disimulasikan sebagai akselerasi.
- Model interoperability memiliki import/export dan validasi numerik untuk format/model yang didukung.
- CI, release, compatibility, dokumentasi, dan benchmark menjadi bukti kualitas setiap rilis.

## 2. Aturan Implementasi

1. **Implementasi nyata, bukan klaim.** Interface, stub, mock, reference kernel, dan capability declaration tidak dihitung sebagai hardware/distributed production implementation.
2. **Tidak ada regresi diam-diam.** Perubahan harus mempertahankan API publik atau disertai migrasi dan catatan breaking change.
3. **Semua backend punya fallback yang eksplisit.** Pemilihan backend harus dapat diperiksa; jangan diam-diam mengklaim SIMD/OpenBLAS/GPU aktif ketika eksekusi sebenarnya memakai Pure Go/host memory.
4. **Reproducible.** Benchmark, test, dan hasil validasi mencatat versi Go, OS, arsitektur, CPU, backend, thread count, serta konfigurasi.
5. **Cross-platform.** Minimal Linux AMD64, Linux ARM64, dan Windows AMD64 untuk jalur CPU yang relevan. Fitur hardware-specific boleh memiliki matriks dukungan tersendiri.
6. **Tidak menandai task selesai hanya karena build berhasil.** Selesaikan seluruh acceptance criteria dan lampirkan bukti CI/benchmark.
7. **Perubahan dilakukan bertahap** pada branch `adhitiad_gpt`; jangan mengubah `main` secara langsung. Sinkronisasi/merge ke `main` dilakukan setelah review, CI hijau, dan verifikasi diff.

## 3. Work Breakdown

### P0 — Repository Integrity, CI, dan Release Gate

**Tujuan:** Membuat status rilis dapat dipercaya dan kegagalan CI dapat ditindaklanjuti.

- [ ] Investigasi dan perbaiki kegagalan race test Linux ARM64 pada workflow CI.
- [ ] Jalankan ulang seluruh matriks: Linux AMD64, Linux ARM64, dan Windows AMD64.
- [ ] Pastikan test normal, race, vet, formatting, examples, no-CGo, dan build tags berjalan sesuai dukungan platform.
- [ ] Pisahkan kegagalan lingkungan/toolchain dari bug kode; simpan log dan reproducer untuk setiap kegagalan.
- [ ] Tambahkan release gate: seluruh required checks harus lulus sebelum tag/release.
- [ ] Validasi tag, changelog, module version, package documentation, dan checksum.
- [ ] Tambahkan smoke test instalasi module dari tag rilis.
- [ ] Perbarui komentar package root yang masih menyebut framework pre-1.0 agar konsisten dengan versi dan kemampuan aktual.
- [ ] Dokumentasikan dukungan OS/arsitektur/backend dan known limitations.

**Acceptance criteria**
- [ ] Required CI checks hijau pada semua platform yang dinyatakan supported.
- [ ] Race test Linux ARM64 lulus atau dinyatakan unsupported dengan alasan teknis dan exclusion yang eksplisit serta terdokumentasi.
- [ ] Release tidak dapat dipublikasikan ketika required checks gagal.
- [ ] Tag rilis dapat diunduh dan digunakan sebagai Go module pada clean environment.

### P1 — Core Implementation Audit dan Correctness

**Tujuan:** Membuktikan bahwa core engine benar secara numerik, aman, dan konsisten.

- [ ] Audit seluruh API tensor: shape, stride, dtype, device, layout, view, slicing, broadcasting, indexing, dan ownership.
- [ ] Audit operasi tensor: unary, binary, reduction, matrix multiplication, convolution, pooling, normalization, dan operasi pendukung.
- [ ] Verifikasi error handling untuk shape mismatch, invalid dtype, overflow, out-of-bounds, dan operasi pada device yang tidak kompatibel.
- [ ] Audit autograd: graph lifecycle, gradient accumulation, backward ordering, detach, no-grad, retain/release graph, dan custom gradient.
- [ ] Uji numerical gradient dengan finite-difference/gradient checking.
- [ ] Audit neural network layers, initialization, loss functions, optimizer, scheduler, dan training loop.
- [ ] Uji end-to-end training pada dataset kecil yang deterministic dan pastikan loss/metric bergerak sesuai ekspektasi.
- [ ] Audit inference, serialization state/model, checkpoint, quantization, dan reproducibility.
- [ ] Audit concurrency, race, memory ownership, buffer reuse, pooling, dan resource cleanup.
- [ ] Tambahkan property-based, fuzz, edge-case, dan regression tests untuk operasi kritis.
- [ ] Ukur test coverage per package; prioritaskan jalur numerik dan error path, bukan sekadar mengejar persentase.

**Acceptance criteria**
- [ ] Operasi numerik inti memiliki expected-value tests dan toleransi numerik yang terdokumentasi.
- [ ] Gradient checking lulus pada seluruh operator autograd yang dinyatakan supported.
- [ ] Training dan inference end-to-end dapat direproduksi melalui contoh dan CI.
- [ ] Tidak ada race/resource leak yang diketahui pada jalur yang didukung.
- [ ] API yang belum didukung mengembalikan error eksplisit, bukan hasil yang menyesatkan.

### P2 — CPU Backend Production, SIMD, dan OpenBLAS

**Tujuan:** Menjadikan Pure Go, SIMD, dan OpenBLAS sebagai jalur CPU yang benar-benar terintegrasi dan terukur.

#### P2.1 Pure Go baseline
- [ ] Tetapkan Pure Go sebagai baseline backend yang selalu tersedia.
- [ ] Optimalkan kernel penting: elementwise, reductions, transpose, matmul, convolution, dan memory copy.
- [ ] Implementasikan parallel execution dengan batas thread yang dapat dikonfigurasi.
- [ ] Hindari alokasi sementara yang tidak perlu; ukur allocation count dan bytes/op.
- [ ] Pastikan deterministic behavior sesuai kontrak operasi.

#### P2.2 SIMD — dari experimental menjadi implemented
- [ ] Audit implementasi SIMD saat ini dan petakan instruksi/arsitektur yang benar-benar didukung.
- [ ] Implementasikan SIMD kernel untuk operasi prioritas dengan scalar fallback.
- [ ] Sediakan dispatch berdasarkan CPU feature detection yang aman.
- [ ] Pastikan alignment, tail handling, overflow, dan floating-point tolerance benar.
- [ ] Sediakan build/test untuk arsitektur yang didukung dan fallback untuk yang tidak didukung.
- [ ] Benchmark SIMD terhadap Pure Go pada workload identik.
- [ ] Jangan mengaktifkan SIMD jika tidak tersedia atau tidak terbukti lebih tepat untuk workload tersebut.

**Acceptance criteria SIMD**
- [ ] SIMD bukan lagi status experimental untuk operasi dan arsitektur yang secara eksplisit didukung.
- [ ] Test membuktikan hasil SIMD setara dalam toleransi yang ditentukan.
- [ ] Runtime melaporkan kernel/dispatch yang benar-benar digunakan.
- [ ] Benchmark menunjukkan hasil yang dapat direproduksi; tidak diwajibkan selalu lebih cepat untuk setiap ukuran input.

#### P2.3 OpenBLAS — dari optional menjadi backend resmi yang terintegrasi
- [ ] Definisikan kontrak backend BLAS dan mapping dtype/layout/transpose.
- [ ] Implementasikan OpenBLAS adapter untuk operasi linear algebra yang didukung.
- [ ] Kelola CGo, library discovery, linking, dan runtime loading dengan error yang jelas.
- [ ] Sediakan build tags/configuration agar pengguna dapat memilih Pure Go, SIMD, atau OpenBLAS.
- [ ] Atur thread count agar tidak terjadi oversubscription dengan scheduler Go.
- [ ] Validasi numerical parity dan error handling.
- [ ] Sediakan dokumentasi instalasi per OS yang didukung serta CI untuk build/test OpenBLAS.

**Acceptance criteria OpenBLAS**
- [ ] OpenBLAS menjadi backend resmi yang dapat diaktifkan dan diuji, bukan sekadar eksperimen opsional tanpa kontrak.
- [ ] Build tanpa OpenBLAS tetap berjalan melalui fallback Pure Go/SIMD.
- [ ] Build dengan OpenBLAS berhasil pada platform yang dinyatakan supported.
- [ ] Benchmark membandingkan Pure Go, SIMD, dan OpenBLAS pada ukuran input yang sama.

#### P2.4 Comparative benchmark
- [ ] Buat benchmark suite untuk micro-kernel dan workload model-level.
- [ ] Ukur latency, throughput, allocations, peak memory, scaling terhadap thread count, dan variance.
- [ ] Sertakan ukuran kecil, sedang, besar, serta workload yang memory-bound dan compute-bound.
- [ ] Simpan baseline hasil benchmark dan deteksi regresi yang signifikan.
- [ ] Publikasikan metodologi dan batas interpretasi hasil.

**Acceptance criteria CPU**
- [ ] Setiap backend memiliki benchmark yang dapat dijalankan ulang.
- [ ] Hasil mencatat hardware/software environment dan konfigurasi.
- [ ] Tidak ada klaim “lebih cepat” tanpa data pembanding yang setara.

### P3 — Compiler dan Execution Runtime

**Tujuan:** Mengubah compiler dari fondasi menjadi pipeline graph execution yang berfungsi.

- [ ] Tetapkan IR dan kontrak graph dengan schema/versioning yang jelas.
- [ ] Implementasikan graph capture/tracing untuk operasi yang didukung.
- [ ] Implementasikan shape/type inference dan validation.
- [ ] Implementasikan graph lowering ke backend execution plan.
- [ ] Implementasikan constant folding, dead-code elimination, operator fusion, dan layout optimization.
- [ ] Implementasikan memory planning, buffer reuse, dan lifetime analysis.
- [ ] Integrasikan compiler dengan CPU backend; backend lain mengikuti capability nyata.
- [ ] Sediakan eager fallback untuk graph/operator yang belum dapat dikompilasi.
- [ ] Tambahkan compiler diagnostics, explain plan, profiling, dan cache invalidation.
- [ ] Uji semantic equivalence antara eager dan compiled execution.

**Acceptance criteria**
- [ ] Model yang didukung dapat dikompilasi dan dieksekusi end-to-end.
- [ ] Optimisasi graph memiliki correctness tests dan benchmark.
- [ ] Fallback dan unsupported operator terdeteksi secara eksplisit.
- [ ] Compiler tidak mengubah hasil di luar toleransi numerik yang ditentukan.

### P4 — Model Interoperability

**Tujuan:** Memungkinkan pertukaran model dan tensor dengan ekosistem ML melalui format yang benar-benar didukung.

- [ ] Inventarisasi format dan operator target; prioritaskan ONNX sebagai jalur interoperabilitas awal.
- [ ] Implementasikan importer dengan validasi schema, opset, tensor, dtype, dan graph.
- [ ] Implementasikan exporter untuk subset GoTorch yang didukung.
- [ ] Petakan operator dan dokumentasikan unsupported operators.
- [ ] Implementasikan weight/state mapping dan konversi layout/dtype.
- [ ] Buat golden tests dari model referensi dan bandingkan output numerik.
- [ ] Uji model kecil dan model representatif yang lebih kompleks.
- [ ] Pastikan file model tidak dapat menyebabkan resource exhaustion tanpa batas; validasi ukuran, dimensi, dan metadata.

**Acceptance criteria**
- [ ] Import/export berjalan pada subset format/operator yang dinyatakan supported.
- [ ] Hasil inferensi dibandingkan dengan runtime referensi menggunakan toleransi per dtype.
- [ ] Unsupported graph/operator menghasilkan diagnostic yang dapat ditindaklanjuti.
- [ ] Dokumentasi compatibility matrix tersedia.

### P5 — Distributed Computing Production

**Tujuan:** Menjadikan distributed computing mampu menjalankan workload nyata lintas proses/node, bukan hanya fondasi worker atau collective.

- [ ] Tetapkan distributed execution model: worker, coordinator, rank, world size, topology, dan lifecycle.
- [ ] Implementasikan transport antarnode dengan timeout, cancellation, retry policy, backpressure, dan connection management.
- [ ] Sediakan TLS dan autentikasi antarnode; jangan mengekspos endpoint worker tanpa kontrol akses.
- [ ] Implementasikan collective operations yang diperlukan: broadcast, all-reduce, reduce, all-gather, dan barrier.
- [ ] Implementasikan partitioning/sharding untuk tensor dan workload.
- [ ] Integrasikan distributed autograd dan gradient synchronization.
- [ ] Implementasikan checkpoint/recovery dan rescheduling ketika worker gagal.
- [ ] Tambahkan heartbeat, health state, metrics, tracing, dan structured logs.
- [ ] Tangani partial failure, network partition, duplicate message, timeout, dan shutdown.
- [ ] Sediakan local multi-process test dan multi-node integration test.
- [ ] Benchmark scaling 1, 2, 4, dan lebih banyak worker; ukur communication overhead dan throughput.
- [ ] Dokumentasikan batas dukungan topologi, transport, dan ukuran workload.

**Acceptance criteria**
- [ ] Training/inference workload yang dinyatakan supported berjalan pada lebih dari satu proses dan lebih dari satu host.
- [ ] Collective operations lulus correctness tests terhadap hasil single-node.
- [ ] Worker failure dan restart memiliki hasil yang deterministik sesuai recovery contract.
- [ ] Security, timeout, cancellation, observability, dan resource cleanup diuji.
- [ ] Benchmark menunjukkan scaling efficiency dan communication overhead; tidak boleh mengklaim production-ready tanpa multi-node evidence.

### P6 — GPU Hardware Backend

**Tujuan:** Mengganti klaim GPU reference-only menjadi eksekusi pada perangkat GPU nyata.

- [ ] Pertahankan host-memory reference backend untuk testing dan fallback; beri label yang tidak ambigu.
- [ ] Tentukan backend GPU pertama berdasarkan akses hardware, toolchain, lisensi, dan target OS.
- [ ] Implementasikan device discovery dan capability query dari runtime/vendor yang nyata.
- [ ] Implementasikan device memory allocation, transfer host-device, synchronization, stream/queue, dan lifecycle.
- [ ] Implementasikan kernel nyata untuk operasi prioritas: elementwise, reduction, matmul, dan operasi neural network bertahap.
- [ ] Integrasikan dispatch compiler/runtime dan fallback CPU.
- [ ] Implementasikan error propagation, device loss handling, dan resource cleanup.
- [ ] Tambahkan hardware integration tests yang hanya berjalan pada runner dengan GPU tersedia.
- [ ] Benchmark transfer overhead, kernel latency, throughput, dan CPU comparison.

**Acceptance criteria**
- [ ] Setidaknya satu backend GPU menjalankan kernel pada perangkat keras fisik yang didukung.
- [ ] Test membuktikan data benar-benar berada dan diproses pada device memory.
- [ ] Runtime dapat membedakan GPU hardware execution dari reference/host-memory execution.
- [ ] Dokumentasi menyebut vendor, model/runtime, OS, driver, dan operasi yang didukung.

### P7 — TPU dan NPU Hardware Backend

**Tujuan:** Mengubah adapter/capability foundation menjadi integrasi perangkat nyata secara bertahap.

- [ ] Pilih target TPU/NPU pertama berdasarkan ketersediaan perangkat dan runtime vendor.
- [ ] Implementasikan discovery, capability negotiation, memory/transfer, execution, synchronization, dan error handling.
- [ ] Implementasikan operator subset dan compiler lowering yang sesuai dengan runtime target.
- [ ] Tambahkan hardware-specific integration tests dan numerical parity tests.
- [ ] Sediakan CPU/GPU fallback ketika device tidak tersedia atau operator tidak didukung.
- [ ] Dokumentasikan dukungan perangkat, runtime, driver, OS, dan keterbatasan.
- [ ] Jangan menandai TPU/NPU implemented sebelum eksekusi fisik dibuktikan.

**Acceptance criteria**
- [ ] Minimal satu target TPU/NPU nyata memiliki jalur eksekusi tervalidasi sebelum backend tersebut dinyatakan implemented.
- [ ] Capability discovery tidak menyamakan adapter tersedia dengan perangkat tersedia.
- [ ] Fallback, diagnostics, dan compatibility matrix teruji.

### P8 — Integration, API Stability, dan Developer Experience

- [ ] Integrasikan tensor, autograd, compiler, runtime, backend, distributed, interop, training, dan inference melalui kontrak yang konsisten.
- [ ] Audit public API, package boundaries, error model, context/cancellation, dan resource ownership.
- [ ] Sediakan end-to-end examples untuk CPU, SIMD, OpenBLAS, compiled execution, interoperability, dan distributed.
- [ ] Sediakan hardware examples hanya untuk perangkat yang benar-benar didukung.
- [ ] Tambahkan compatibility tests untuk contoh dan API publik.
- [ ] Dokumentasikan konfigurasi backend dan cara memeriksa backend yang aktif.
- [ ] Sediakan migration guide untuk breaking changes.

**Acceptance criteria**
- [ ] Contoh yang dipublikasikan dapat dijalankan pada environment yang dinyatakan.
- [ ] Public API dan compatibility policy terdokumentasi.
- [ ] Seluruh komponen utama terintegrasi dalam minimal satu workflow end-to-end.

### P9 — Final Verification dan Release

- [ ] Jalankan seluruh unit, integration, race, fuzz, numerical, compatibility, dan hardware tests yang relevan.
- [ ] Jalankan benchmark CPU/backend dan distributed pada environment terdokumentasi.
- [ ] Audit dependency, license, supply chain, dan security-sensitive transport/file parsing.
- [ ] Perbarui README, package docs, architecture docs, examples, changelog, dan support matrix.
- [ ] Pastikan tidak ada dokumentasi yang menyebut status lama atau kemampuan yang belum tersedia.
- [ ] Buat release candidate dan lakukan clean-install verification.
- [ ] Terbitkan release hanya setelah seluruh required gates lulus.

**Acceptance criteria**
- [ ] CI required checks hijau.
- [ ] Benchmark dan compatibility report terlampir.
- [ ] Release notes mencantumkan fitur, batasan, platform, backend, dan breaking changes.
- [ ] Tidak ada klaim production/hardware support tanpa bukti test pada target nyata.

---

## 4. Definition of Done Global

Sebuah subsistem hanya boleh diubah menjadi **Implemented** apabila semua hal berikut terpenuhi:

- [ ] Kode produksi tersedia dan terintegrasi dengan API/runtime GoTorch.
- [ ] Tidak hanya berupa interface, stub, mock, simulator, atau reference implementation.
- [ ] Unit tests, edge-case tests, dan integration tests relevan lulus.
- [ ] Numerical correctness/parity dibuktikan jika subsistem melakukan komputasi numerik.
- [ ] Race, memory ownership, cancellation, dan resource lifecycle ditangani jika relevan.
- [ ] CI menjalankan test pada platform/backend yang dinyatakan supported.
- [ ] Benchmark tersedia untuk klaim performa.
- [ ] Dokumentasi penggunaan, konfigurasi, compatibility, dan limitation diperbarui.
- [ ] Evidence berupa CI run, benchmark output, test report, atau hardware test disimpan/ditautkan.

## 5. Target Status Akhir

| Area | Status awal | Status akhir yang diwajibkan | Bukti wajib |
|---|---|---|---|
| Core implementation | Perlu audit mendalam | Implemented & validated | Numerical, integration, race, fuzz tests |
| CPU performance | Perlu pembuktian komparatif | Implemented & benchmarked | Pure Go/SIMD/OpenBLAS comparison |
| SIMD | Experimental | Implemented untuk target yang didukung | Feature dispatch, parity, benchmark |
| OpenBLAS | Optional | Official integrated backend | Build/test matrix, parity, benchmark |
| Distributed computing | Fondasi dan implementasi awal | Production-capable pada topologi yang didukung | Multi-node tests, fault recovery, security, scaling |
| Model interoperability | Perlu validasi lebih lanjut | Implemented untuk format/operator yang dinyatakan | Import/export, reference parity |
| Compiler | Perlu validasi lebih lanjut | End-to-end graph compiler | IR, optimization, execution, parity |
| GPU | Reference implementation | Hardware-accelerated backend | Physical device execution tests |
| TPU/NPU | Adapter/capability foundation | Hardware backend untuk target nyata | Device execution tests |
| Release integrity | CI perlu perbaikan | Release-gated and reproducible | Green CI, clean install, release audit |

## 6. Urutan Eksekusi dan Ketergantungan

Urutan utama:

1. P0 — CI dan release integrity.
2. P1 — Core correctness, karena semua subsistem bergantung pada fondasi numerik dan memory safety.
3. P2 — CPU backend, SIMD, OpenBLAS, dan benchmark baseline.
4. P3 — Compiler/runtime yang terintegrasi dengan CPU backend.
5. P4 — Model interoperability.
6. P5 — Distributed production, memakai runtime dan tensor contract yang stabil.
7. P6 — GPU hardware backend.
8. P7 — TPU/NPU hardware backend.
9. P8 — Integrasi menyeluruh dan developer experience.
10. P9 — Final verification dan release.

P6 dan P7 dapat berjalan paralel setelah kontrak device/runtime stabil, tetapi masing-masing tetap memerlukan hardware runner dan bukti eksekusi fisik. Distributed dapat dimulai pada level desain dan test harness lebih awal, tetapi status production menunggu P1, P3, transport/security, dan multi-node validation.

## 7. Progress Tracking

Gunakan status berikut untuk setiap subtask:

- **Planned:** belum dikerjakan.
- **In Progress:** sedang dikerjakan, belum memenuhi seluruh acceptance criteria.
- **Blocked:** menunggu keputusan, hardware, dependency, atau akses environment.
- **Implemented:** kode dan integrasi selesai, seluruh acceptance criteria terpenuhi.
- **Verified:** Implemented dan bukti CI/benchmark/hardware test telah direview.

Jangan mengubah status menjadi Implemented atau Verified berdasarkan keberadaan package, interface, mock, dokumentasi, atau build sukses saja.

| Phase | Status | Evidence / PR |
|---|---|---|
| P0 — CI & Release Integrity | Planned | — |
| P1 — Core Correctness | Planned | — |
| P2 — CPU, SIMD & OpenBLAS | Planned | — |
| P3 — Compiler & Runtime | Planned | — |
| P4 — Model Interoperability | Planned | — |
| P5 — Distributed Production | Planned | — |
| P6 — GPU Hardware Backend | Planned | — |
| P7 — TPU/NPU Hardware Backend | Planned | — |
| P8 — Integration & DX | Planned | — |
| P9 — Final Verification & Release | Planned | — |

---

**Catatan penting:** TASK_2 menetapkan sasaran bahwa semua area di atas harus menjadi implemented. Dokumen ini sendiri tidak berarti implementasi kode telah selesai. Klaim selesai harus mengikuti Definition of Done dan bukti teknis yang diwajibkan.
