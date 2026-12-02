# TASK 5 — Advanced Compiler & Kernel Engineering

> **Status:** Planned  
> **Repository:** `adhitiad/gotorch`  
> **Execution branch:** `adhitiad_gpt`  
> **Related plans:** `docs/internal/planning/TASK_2.md` (core readiness), `docs/internal/planning/TASK_4.md` (tensor and numerical contracts). TASK_5 depends on stable operation semantics, dtype/shape/layout rules, aliasing, and reference correctness from TASK_4.  
> **Primary target:** Compiler dan kernel execution yang benar, dapat dioptimalkan, backend-aware, terukur, dan siap diperluas ke CPU SIMD/BLAS serta accelerator nyata.

---

## 1. Tujuan

Mengembangkan compiler GoTorch dari graph validation, inference, pass dasar, placement, memory planning, dan execution-plan foundation menjadi **compiler execution pipeline** yang benar-benar mampu mengubah graph menjadi rencana eksekusi kernel yang efisien.

TASK_5 berfokus pada empat hasil:

1. **Compiler correctness:** optimisasi tidak mengubah semantik model di luar toleransi numerik yang disepakati.
2. **Kernel quality:** kernel yang dipilih sesuai operasi, dtype, shape, layout, device, dan kemampuan backend.
3. **Execution efficiency:** graph scheduling, fusion, memory reuse, parallelism, dan dispatch mengurangi biaya eksekusi yang dapat diukur.
4. **Observability:** developer dapat memeriksa graph, pass, kernel selection, memory plan, dan alasan fallback tanpa membocorkan isi tensor atau parameter model.

Dokumen ini bukan klaim bahwa seluruh kemampuan compiler sudah tersedia. Kode, test, benchmark, dan laporan compatibility wajib menjadi bukti penyelesaian setiap fase.

## 2. Baseline yang Harus Dipertahankan dan Diverifikasi

Dokumentasi compiler saat ini mencatat fondasi berikut. Kondisi aktual wajib diperiksa ulang pada branch `adhitiad_gpt` sebelum implementasi dimulai karena branch dapat berbeda dari `main`.

- [ ] Typed DAG IR dengan `GraphID`, `NodeID`, `ValueID`, node, value, dan constant storage.
- [ ] IR schema versioning melalui `IRVersion`.
- [ ] Operator schema/registry untuk arity, dtype, validation, dan inference.
- [ ] Static dtype/shape inference dan graph semantic validation.
- [ ] Pass dasar: shape propagation, constant folding, common-subexpression elimination, dead-code elimination, layout propagation, dan fusion terbatas.
- [ ] Fusion legality checks untuk consumer count, dtype, dan side-effect boundary.
- [ ] Backend placement policy dengan coverage/capability dan fallback yang eksplisit.
- [ ] Execution-plan dan memory-plan foundation, termasuk live range, slot reuse, peak-byte estimate, serta alias-safety validation.
- [ ] Compile cache yang dibatasi ukuran dan menggunakan metadata struktur/backend.
- [ ] Kernel/backend contract dan deterministic registry dispatch pada package `compute`.

### Batasan baseline yang tidak boleh dianggap sudah selesai

- [ ] Dynamic/symbolic shape belum boleh dianggap tersedia sebelum kontrak dan implementasinya lulus test.
- [ ] Layout/stride optimization belum boleh dianggap tersedia hanya karena layout propagation ada.
- [ ] Fusion pattern yang terdaftar belum membuktikan kernel fused benar-benar lebih cepat.
- [ ] Placement ke accelerator reference/host-memory tidak boleh disebut hardware execution.
- [ ] Compile cache belum dianggap aman sampai key, invalidation, lifetime, dan concurrent access dibuktikan.
- [ ] Execution plan belum dianggap compiler production sampai dapat dieksekusi end-to-end dan dibandingkan terhadap reference/eager path.

**Aturan:** Jangan mengulang implementasi yang telah benar. Audit terlebih dahulu, pertahankan kontrak yang valid, lalu kerjakan gap yang terukur.

## 3. Prinsip Arsitektur

### 3.1 Pemisahan IR

Compiler wajib memisahkan tiga lapisan:

1. **Graph IR:** representasi operasi model yang independen terhadap backend.
2. **Lowered/Kernel IR:** representasi operasi yang sudah diturunkan menjadi kernel atau kelompok kernel dengan kontrak dtype, shape, layout, device, dan resource.
3. **Execution Plan:** urutan eksekusi, dependency, buffer slot, backend terpilih, synchronization, dan kebijakan scheduling.

Jangan mengikat Graph IR pada instruksi CPU, API GPU vendor, CGo, atau detail OS tertentu.

### 3.2 Backend-neutral dan capability-driven

- Compiler berinteraksi dengan kontrak backend, bukan implementasi vendor secara langsung.
- Backend melaporkan dukungan operasi, dtype, layout, shape limits, alignment, determinism, workspace, dan kemampuan eksekusi yang relevan.
- Pemilihan backend harus didasarkan pada capability yang benar-benar tersedia.
- CPU reference tetap menjadi jalur correctness/fallback.
- SIMD, OpenBLAS, dan accelerator hanya dipilih ketika backend benar-benar dapat menjalankan invocation.
- Fallback harus terdeteksi dan dilaporkan, bukan disembunyikan.

### 3.3 Correctness terlebih dahulu

- Setiap optimization pass memiliki precondition, postcondition, invariant, dan test.
- Setiap fused/lowered kernel dibandingkan dengan jalur reference.
- Floating-point reassociation, contraction/FMA, reduction ordering, dan precision mode harus mengikuti kebijakan numerik eksplisit.
- Side-effect, aliasing, mutation, synchronization, dan cancellation menjadi batas optimisasi.
- Optimisasi yang tidak dapat membuktikan legality wajib dilewati dengan diagnostic yang aman.

### 3.4 Compile-time versus runtime

- Compile-time melakukan validasi, inference, transformasi graph, lowering, placement, scheduling, dan planning.
- Runtime menjalankan execution plan, kernel dispatch, buffer lifecycle, cancellation, synchronization, serta telemetry.
- Nilai input dan parameter dinamis tidak boleh tertanam ke cache/plan secara tidak sengaja.
- Hindari compile work berulang untuk graph dan konfigurasi yang setara.

---

## 4. Work Breakdown

## P5.0 — Audit dan Branch Baseline

**Tujuan:** Menetapkan baseline nyata yang akan dikembangkan.

- [ ] Sinkronkan pemahaman struktur compiler pada `adhitiad_gpt` dengan source dan dokumentasi yang benar-benar ada pada branch tersebut.
- [ ] Bandingkan file compiler, compute, runtime, scheduler, memory, dan tests dengan `main`; dokumentasikan perbedaan tanpa melakukan merge otomatis.
- [ ] Inventarisasi API publik, IR version, op schema, pass, execution plan, memory plan, placement, compile cache, kernel backend, dan dispatch.
- [ ] Petakan setiap fitur ke salah satu status: Implemented, Partial, Experimental, Reference-only, atau Missing.
- [ ] Jalankan seluruh compiler/compute/runtime tests dan simpan baseline CI.
- [ ] Tambahkan benchmark baseline untuk graph kecil, graph besar, matmul, elementwise chain, dan workload inference representatif.
- [ ] Identifikasi bug correctness, stale documentation, API duplication, dan dependency cycle.
- [ ] Buat dependency map antar compiler, compute, runtime, tensor, storage, memory, dan scheduler.

**Acceptance criteria**
- [ ] Audit berisi file/API dan bukti test untuk setiap status.
- [ ] Tidak ada implementasi ulang hanya karena dokumentasi belum lengkap.
- [ ] Baseline benchmark dapat direproduksi.
- [ ] Risiko dan urutan pengerjaan disepakati di dokumen engineering log/PR.

## P5.1 — Graph IR dan Semantic Contract

**Tujuan:** Menjadikan Graph IR eksplisit, konsisten, tervalidasi, dan aman untuk transformasi.

- [ ] Definisikan invariant graph: stable identity, producer/consumer, topological order, graph outputs, side effects, dan graph ownership.
- [ ] Perkuat operator schema: input/output arity, dtype constraints, shape constraints, layout constraints, attributes, alias behavior, side effects, dan differentiability metadata bila relevan.
- [ ] Tambahkan registry validation yang menolak schema duplikat atau tidak lengkap.
- [ ] Definisikan typed attributes; hindari ketergantungan pada `map[string]any` tanpa validasi schema.
- [ ] Definisikan value semantics: immutable value, mutable state, alias/view, constant, parameter, temporary, dan external input.
- [ ] Definisikan layout/stride contract agar compiler tidak mengasumsikan contiguous ketika operasi/backend tidak mendukungnya.
- [ ] Definisikan device placement metadata dan aturan perpindahan device.
- [ ] Definisikan error taxonomy dengan GraphID/NodeID/ValueID/operator dan diagnostic yang tidak berisi tensor data.
- [ ] Tetapkan aturan versioning dan compatibility IR.
- [ ] Tambahkan graph clone, structural fingerprint, dan deterministic graph dump untuk kebutuhan debug/cache.
- [ ] Tambahkan graph validator setelah setiap transformasi yang mengubah struktur.

**Acceptance criteria**
- [ ] Invalid graph/schema/attribute ditolak sebelum kernel dieksekusi.
- [ ] Graph transformations mempertahankan ID/reference consistency sesuai kontrak.
- [ ] Structural fingerprint deterministik dan sensitif terhadap semantik graph.
- [ ] Graph dump tidak menampilkan payload tensor atau parameter model.
- [ ] Test mencakup cycle, orphan values, duplicate IDs, invalid producer, malformed attributes, side effects, dan overflow.

## P5.2 — Shape, Dtype, Layout, dan Constraint Inference

**Tujuan:** Memperluas inference supaya semua keputusan lowering dan kernel selection memiliki metadata yang valid.

- [ ] Audit dan perluas inference untuk semua operator yang didukung.
- [ ] Definisikan aturan dtype promotion atau strict matching secara konsisten; jangan melakukan implicit conversion tanpa kontrak.
- [ ] Definisikan shape inference untuk broadcasting, batched matmul, reduction, transpose, reshape, convolution, pooling, dan operator yang ditambahkan.
- [ ] Definisikan layout/stride inference serta legalitas operasi pada contiguous, strided, dan broadcasted value.
- [ ] Tambahkan symbolic dimension/shape constraint hanya setelah static-shape pipeline stabil.
- [ ] Definisikan constraint solver untuk dimensi yang harus sama, divisibility, rank, dan ukuran yang dibatasi.
- [ ] Tambahkan compile specialization berdasarkan shape/dtype yang tervalidasi.
- [ ] Pastikan unresolved constraint menghasilkan fallback atau error eksplisit.
- [ ] Validasi overflow pada element count, byte size, stride, offset, dan workspace calculation.

**Acceptance criteria**
- [ ] Semua operator compiler-supported memiliki inference dan negative tests.
- [ ] Inference tidak mengubah graph kecuali melalui API assignment yang eksplisit.
- [ ] Layout/stride yang tidak didukung ditolak sebelum dispatch.
- [ ] Symbolic/dynamic shape hanya berstatus implemented bila constraint validation dan execution end-to-end tersedia.
- [ ] Tidak ada silent shape coercion.

## P5.3 — Pass Manager dan Graph Optimization

**Tujuan:** Membangun optimization pipeline yang modular, deterministik, dapat diinspeksi, dan aman.

### Pass manager

- [ ] Definisikan interface pass dengan name, version, required analyses, invalidated analyses, preconditions, postconditions, dan run result.
- [ ] Implementasikan pass registry dan pipeline configuration.
- [ ] Dukung enable/disable, ordering constraints, pass groups, dan pipeline preset.
- [ ] Jalankan validator pada boundary pass yang mengubah graph.
- [ ] Sediakan diagnostics: changed nodes, removed nodes, fused nodes, fallback reason, duration, dan invalidated analysis.
- [ ] Pastikan diagnostics tidak pernah memuat nilai tensor, bobot model, atau data sensitif.
- [ ] Pastikan pipeline deterministik untuk input dan konfigurasi yang sama.

### Optimization passes

- [ ] Canonicalization dan normalization graph.
- [ ] Constant folding yang mematuhi dtype dan floating-point policy.
- [ ] Common-subexpression elimination berbasis structural equivalence.
- [ ] Dead-code elimination dengan side-effect-aware liveness.
- [ ] Algebraic simplification yang aman menurut precision policy.
- [ ] Operator decomposition untuk operator yang belum memiliki kernel native.
- [ ] Operator reordering hanya ketika semantics, alias, dan side-effect membolehkan.
- [ ] Layout propagation dan layout conversion insertion.
- [ ] Fusion legality analysis dan generalized fusion groups.
- [ ] Backend-specific lowering sebagai tahap setelah optimization backend-neutral.
- [ ] Iteration/fixpoint limit agar pipeline tidak berputar tanpa batas.
- [ ] Pass failure harus menjaga graph input/reference tetap dapat dipulihkan.

**Acceptance criteria**
- [ ] Setiap pass memiliki unit tests, invariant tests, dan negative tests.
- [ ] Pass manager menghasilkan urutan eksekusi yang dapat direproduksi.
- [ ] Graph tetap valid setelah setiap pass.
- [ ] Pass yang gagal tidak meninggalkan graph dalam keadaan setengah termutasi.
- [ ] Optimisasi dibandingkan dengan graph reference melalui differential execution.

## P5.4 — Fusion Engine dan Kernel Grouping

**Tujuan:** Memperluas fusion dari beberapa pasangan operasi menjadi fusion groups yang dapat diturunkan menjadi satu atau beberapa kernel nyata.

- [ ] Definisikan fusion group dengan input/output boundary, internal nodes, dependency, dtype, layout, dan device.
- [ ] Buat legality analysis berdasarkan consumer count, aliasing, side effects, shape compatibility, layout, synchronization, dan backend capability.
- [ ] Tambahkan pattern registry yang dapat diperluas tanpa hard-coded branching pada pipeline utama.
- [ ] Prioritaskan elementwise chains dan activation chains.
- [ ] Evaluasi fusion untuk linear + activation dan normalization patterns setelah kernels tersedia.
- [ ] Tentukan batas fusion untuk reduction, transpose, synchronization, external calls, dan operasi dengan efek samping.
- [ ] Tangani multi-output nodes dan fan-out dengan benar.
- [ ] Buat fused op schema yang tervalidasi seperti op biasa.
- [ ] Implementasikan reference fused kernel untuk correctness comparison.
- [ ] Ukur overhead yang dihemat dan biaya register/intermediate/workspace sebelum memilih fusion.
- [ ] Sediakan cara menonaktifkan fusion per pass/pattern untuk debugging.

**Acceptance criteria**
- [ ] Fused graph lulus semantic validation.
- [ ] Output fused execution sesuai reference dalam toleransi dtype.
- [ ] Tidak ada invalid fusion pada fan-out, mutation, side effect, atau aliasing case.
- [ ] Benchmark menunjukkan dampak terhadap launch count, memory traffic, latency, dan throughput.
- [ ] Fusion tidak dipaksakan ketika hasilnya lebih lambat atau lebih boros memori.

## P5.5 — Kernel Contract, Lowering, dan Kernel Selection

**Tujuan:** Menjadikan pemilihan kernel berdasarkan invocation nyata, bukan sekadar nama backend.

- [ ] Definisikan kernel descriptor: operation/pattern, dtype, shape constraints, layout/strides, alignment, device, workspace, determinism, dan supported capability.
- [ ] Definisikan kernel lowering dari fused/unfused graph op ke kernel invocation.
- [ ] Definisikan kernel argument binding yang aman terhadap storage offset dan lifetime.
- [ ] Buat kernel registry dengan unique identity, version, capability metadata, dan precedence yang eksplisit.
- [ ] Implementasikan kernel selection dengan deterministic fallback.
- [ ] Hindari pemilihan kernel berdasarkan capability yang tidak dibuktikan oleh backend.
- [ ] Integrasikan CPU reference, SIMD, dan OpenBLAS sesuai kontrak yang benar-benar tersedia.
- [ ] Sediakan hook untuk backend GPU masa depan tanpa menjadikan vendor SDK dependency core.
- [ ] Definisikan workspace allocation dan release untuk kernel.
- [ ] Definisikan cancellation boundary, synchronization, dan error propagation.
- [ ] Tambahkan dispatch explain output yang aman dan dapat diinspeksi.

**Acceptance criteria**
- [ ] Setiap compiled step menunjuk kernel/backend yang benar-benar dapat menjalankan invocation-nya.
- [ ] Unsupported dtype/layout/shape menghasilkan fallback atau error eksplisit.
- [ ] Kernel selection deterministik untuk capability dan policy yang sama.
- [ ] Tidak ada borrowed tensor/storage reference yang digunakan setelah lifetime berakhir.
- [ ] Reference kernel menjadi oracle correctness bagi optimized kernel.

## P5.6 — CPU Kernel Engineering dan Specialization

**Tujuan:** Memastikan compiler menghasilkan eksekusi CPU yang efisien dan kompatibel dengan strategi hybrid GoTorch.

- [ ] Buat kernel catalog untuk operator prioritas: elementwise, activation, reduction, matmul, transpose, copy, dan fused chains.
- [ ] Terapkan shape-aware kernel selection.
- [ ] Tambahkan blocking/tiling untuk matmul dan operasi memory-bound yang relevan.
- [ ] Tambahkan loop ordering dan cache locality optimization.
- [ ] Integrasikan SIMD vector width, alignment, tail handling, dan ISA feature dispatch.
- [ ] Integrasikan OpenBLAS untuk operasi yang sesuai tanpa mengabaikan biaya staging dan pemanggilan CGo.
- [ ] Gunakan scalar/reference fallback untuk shape kecil atau backend yang tidak tersedia.
- [ ] Atur parallel grain size dan worker count agar tidak terjadi oversubscription dengan BLAS threads.
- [ ] Pertimbangkan NUMA-aware placement setelah terdapat benchmark multi-socket yang relevan.
- [ ] Evaluasi precision mode, FMA, dan deterministic reduction.
- [ ] Sediakan precompiled/AOT specialization untuk bentuk workload yang stabil.
- [ ] JIT/native code generation hanya boleh menjadi subtask terpisah setelah ada bukti bahwa AOT/template specialization tidak cukup dan manfaatnya melampaui kompleksitas, keamanan, serta biaya startup.

**Acceptance criteria**
- [ ] Semua kernel optimized lulus differential tests terhadap reference.
- [ ] SIMD/BLAS selection dapat dibuktikan melalui dispatch diagnostic.
- [ ] Benchmark mengukur full call cost, termasuk staging, dispatch, synchronization, dan allocation.
- [ ] Tidak ada klaim performa tanpa baseline dan environment yang setara.
- [ ] Fallback CPU selalu tersedia pada konfigurasi core tanpa CGo/vendor SDK.

## P5.7 — Execution Planner dan Scheduling

**Tujuan:** Mengubah execution plan menjadi dependency-aware schedule yang dapat dijalankan dengan benar dan efisien.

- [ ] Definisikan execution step, dependencies, input/output bindings, kernel identity, workspace, device, stream/queue, dan effect metadata.
- [ ] Buat topological scheduler yang menghormati dependency dan side-effect ordering.
- [ ] Dukung serial execution sebagai baseline deterministik.
- [ ] Tambahkan parallel scheduling untuk node independen dengan resource limits.
- [ ] Terapkan cost model awal berbasis operation count, tensor bytes, memory traffic, dan backend latency.
- [ ] Hindari parallelism yang menyebabkan memory pressure atau worker oversubscription.
- [ ] Definisikan cancellation dan error propagation dari parent context ke step yang belum berjalan.
- [ ] Definisikan synchronization antar-step dan antar-device.
- [ ] Catat critical path, queue time, execution time, backend, dan fallback.
- [ ] Sediakan explain plan sebelum eksekusi.

**Acceptance criteria**
- [ ] Execution plan selalu menghormati dependency graph.
- [ ] Parallel execution menghasilkan output yang ekuivalen dengan serial/reference execution.
- [ ] Cancellation menghentikan step baru dan membebaskan resource yang sudah dimiliki sesuai kontrak.
- [ ] Scheduler memiliki batas worker dan tidak membuat goroutine tak terbatas.
- [ ] Plan dapat dicetak/diperiksa tanpa menampilkan tensor data.

## P5.8 — Memory Planning dan Buffer Reuse

**Tujuan:** Mengurangi alokasi dan peak memory tanpa melanggar alias/lifetime.

- [ ] Audit live-range analysis terhadap graph dengan fan-out, multi-output, side effects, dan asynchronous execution.
- [ ] Definisikan lifetime start/end untuk input, output, temporary, constant, parameter, workspace, dan transfer buffer.
- [ ] Perbaiki slot allocation agar hanya value yang tidak overlap dan compatible yang berbagi storage.
- [ ] Masukkan dtype, alignment, device, layout, size, dan alias constraints ke compatibility check.
- [ ] Tambahkan memory budget dan graceful failure/fallback saat budget tidak cukup.
- [ ] Definisikan arena/pool lifecycle dan ownership.
- [ ] Dukung workspace reuse dengan batas concurrency.
- [ ] Pertimbangkan in-place operation hanya bila alias analysis membuktikan aman.
- [ ] Bedakan host memory dan device memory dalam memory plan.
- [ ] Untuk asynchronous backend, slot tidak boleh digunakan ulang sebelum completion event terkait selesai.
- [ ] Validasi estimator PeakBytes/TotalBytes dengan runtime allocation telemetry.

**Acceptance criteria**
- [ ] Tidak ada dua value yang masih live/alias-constrained menggunakan slot mutable yang sama secara tidak sah.
- [ ] Buffer reuse tidak mengubah hasil numerik.
- [ ] Peak memory estimate dibandingkan terhadap pemakaian runtime aktual.
- [ ] Memory budget, allocation failure, dan cleanup memiliki tests.
- [ ] No leak/double release/use-after-release pada race dan stress tests.

## P5.9 — Compile Cache, Specialization Cache, dan Autotuning

**Tujuan:** Menghindari compile berulang serta memilih konfigurasi kernel yang terbukti cocok.

### Compile cache

- [ ] Audit key agar merepresentasikan semantik graph, bukan hanya GraphID, node/value count, dan metadata input/output.
- [ ] Masukkan IR version, structural fingerprint, compile options, precision policy, compiler/pass versions, backend identity/version, device architecture, dan relevant capabilities.
- [ ] Pastikan model parameter dan runtime input tidak menjadi bagian key kecuali memang merupakan compile-time constant yang didefinisikan kontraknya.
- [ ] Definisikan invalidation ketika graph, pass, kernel, backend, driver/runtime, atau compile option berubah.
- [ ] Gunakan eviction policy dengan accounting yang akurat dan observability untuk hit/miss/eviction.
- [ ] Uji Graph.Clone dan graph transform agar tidak menghasilkan cache collision.
- [ ] Uji concurrent Get/Put/Invalidate/Clear dan plan lifecycle.
- [ ] Tetapkan cache byte limit dan batas jumlah entry.

### Autotuning

- [ ] Definisikan tuning candidate dan ruang pencarian yang dibatasi.
- [ ] Lakukan warm-up dan beberapa pengukuran; gunakan statistik yang sesuai (median/p95/variance).
- [ ] Ukur latency, throughput, memory, workspace, dan compile overhead.
- [ ] Simpan tuning result dengan hardware/backend/compiler fingerprint.
- [ ] Cache hasil tuning dengan invalidation yang aman.
- [ ] Sediakan deterministic mode untuk test/reproducibility.
- [ ] Jangan autotune ketika overhead melebihi manfaat atau workload tidak stabil.
- [ ] Sediakan fallback ke configuration default.

**Acceptance criteria**
- [ ] Cache key tidak menyebabkan reuse plan yang salah antar graph/configuration.
- [ ] Cache memory accounting dan invalidation lulus stress tests.
- [ ] Autotuning memilih kandidat berdasarkan hasil pengukuran, bukan asumsi.
- [ ] Hasil tuning tidak dipakai lintas hardware/backend fingerprint yang tidak kompatibel.
- [ ] Compiler tetap dapat berjalan tanpa autotuning.

## P5.10 — Runtime Integration, Diagnostics, dan Profiling

**Tujuan:** Menyambungkan compiler dengan runtime sehingga hasil compile dapat dieksekusi dan ditelusuri.

- [ ] Integrasikan compile pipeline ke runtime session/executor.
- [ ] Implementasikan lifecycle untuk compile, execute, cancel, close, dan cache cleanup.
- [ ] Sediakan eager/reference execution untuk differential testing.
- [ ] Sediakan compiled execution untuk workload yang didukung.
- [ ] Tambahkan compiler diagnostics per pass dan explain execution plan.
- [ ] Tambahkan per-kernel metrics: compile time, dispatch time, queue time, kernel time, synchronization, transfer, allocations, dan workspace.
- [ ] Sediakan trace/correlation ID untuk satu compilation dan satu execution.
- [ ] Pastikan diagnostics tidak memuat payload tensor, parameter, atau input sensitif.
- [ ] Buat profiler output machine-readable dan versioned.
- [ ] Tambahkan benchmark command/tool yang dapat membandingkan eager vs compiled.
- [ ] Pastikan runtime shutdown menunggu/menangani operasi in-flight sesuai lifecycle contract.

**Acceptance criteria**
- [ ] Graph yang didukung dapat di-compile dan dieksekusi end-to-end.
- [ ] Eager/reference dan compiled path menghasilkan output yang ekuivalen.
- [ ] Profiling dapat memisahkan compile overhead dan execution time.
- [ ] Cancellation/Close tidak meninggalkan goroutine, storage, atau backend resource.
- [ ] Explain plan dan profiler report dapat digunakan untuk debugging tanpa kebocoran data.

## P5.11 — Correctness, Performance, dan Regression Suite

**Tujuan:** Membuktikan compiler dan kernel meningkatkan eksekusi tanpa merusak correctness atau stabilitas.

- [ ] Buat graph corpus untuk operasi tunggal, chain, fan-out, multi-output, side-effect, dan graph besar.
- [ ] Buat differential tests antara eager/reference dan compiled/optimized.
- [ ] Buat numerical tests untuk FP32/FP64 dan dtype tambahan saat tersedia.
- [ ] Tambahkan gradient parity tests untuk graph yang mendukung autograd.
- [ ] Tambahkan property-based dan fuzz tests pada graph construction, validation, pass, cache key, dan planner.
- [ ] Tambahkan race/stress tests untuk concurrent compile dan execution.
- [ ] Buat benchmark untuk graph compile time, first-run latency, steady-state latency, throughput, allocations, peak memory, dan scaling.
- [ ] Bandingkan baseline tanpa optimization, dengan optimization, serta backend yang tersedia.
- [ ] Gunakan workload kecil, sedang, besar, compute-bound, dan memory-bound.
- [ ] Catat hardware, OS, Go version, CPU ISA, backend, threads, precision, dan build tags.
- [ ] Tentukan regression threshold berdasarkan baseline yang stabil; hindari flaky performance gate.
- [ ] Pisahkan correctness gate wajib dari performance signal/report.

**Acceptance criteria**
- [ ] Semua compiler/compute/runtime tests yang relevan lulus pada CI.
- [ ] Differential correctness tests lulus dengan toleransi per dtype yang terdokumentasi.
- [ ] Benchmark dapat direproduksi dan menyertakan metodologi.
- [ ] Performance regression terdeteksi tanpa membuat CI rentan noise.
- [ ] Tidak ada optimisasi yang diaktifkan default sebelum correctness dan manfaatnya terbukti.

## P5.12 — Documentation dan Release Readiness

- [ ] Perbarui `docs/public/guides/COMPILER.md` sesuai perilaku yang benar-benar implemented.
- [ ] Perbarui `docs/public/guides/ARCHITECTURE.md` dan `CORE_CONTRACTS.md` jika kontrak berubah.
- [ ] Tambahkan compiler pipeline lifecycle diagram dan execution-plan example.
- [ ] Dokumentasikan supported ops, dtype, shapes, layouts, backend, dan known limitations.
- [ ] Dokumentasikan cara membaca pass diagnostics, explain plan, dispatch decision, dan profile.
- [ ] Tambahkan tutorial graph compile serta eager-versus-compiled validation.
- [ ] Tambahkan migration note untuk IR/API breaking changes.
- [ ] Pastikan internal task dan public docs tidak mengklaim fitur yang belum terbukti.
- [ ] Tambahkan seluruh required tests ke release gate sesuai dukungan platform.

**Acceptance criteria**
- [ ] Dokumentasi cocok dengan implementasi dan CI.
- [ ] Contoh compile dapat dijalankan di clean environment.
- [ ] Compatibility matrix compiler/operator/backend tersedia.
- [ ] Tidak ada klaim JIT, hardware execution, atau speedup tanpa bukti.

---

## 5. Urutan Implementasi dan Dependency

| Urutan | Phase | Dependency | Hasil utama |
|---|---|---|---|
| 1 | P5.0 Audit | TASK_2 baseline | Gap map dan baseline evidence |
| 2 | P5.1 Graph IR | P5.0 | Semantic-safe IR |
| 3 | P5.2 Inference | P5.1 | Valid shape/dtype/layout constraints |
| 4 | P5.3 Pass Manager | P5.1–P5.2 | Deterministic optimization pipeline |
| 5 | P5.4 Fusion | P5.3 | Validated fusion groups |
| 6 | P5.5 Kernel Lowering | P5.1–P5.4 | Kernel invocation plan |
| 7 | P5.6 CPU Kernels | P5.5 + TASK_2 P2 | Specialized CPU dispatch |
| 8 | P5.7 Execution Planner | P5.5–P5.6 | Dependency-aware schedule |
| 9 | P5.8 Memory Planner | P5.7 | Safe buffer reuse |
| 10 | P5.9 Cache/Autotuning | P5.5–P5.8 | Reusable compiled plan and measured tuning |
| 11 | P5.10 Runtime Integration | P5.7–P5.9 | End-to-end compiled execution |
| 12 | P5.11 Validation | All previous phases | Correctness/performance evidence |
| 13 | P5.12 Documentation | All previous phases | Release-ready compiler documentation |

GPU/TPU/NPU lowering dapat ditambahkan setelah device/runtime contract dan backend hardware tersedia. TASK_5 tidak boleh mengklaim accelerator support hanya karena compiler memiliki abstraksi device.

## 6. Definition of Done

Setiap fitur compiler/kernel hanya dapat diberi status **Implemented** jika:

- [ ] Kode produksi tersedia dan dipakai oleh jalur compile/execute.
- [ ] Kontrak API, precondition, postcondition, dan lifecycle terdokumentasi.
- [ ] Unit, negative, integration, dan regression tests lulus.
- [ ] Differential tests membandingkan hasil dengan reference/eager path.
- [ ] Numerical tolerance dan deterministic behavior didefinisikan.
- [ ] Graph invariant, aliasing, side effects, memory lifecycle, dan cancellation ditangani.
- [ ] Race/stress tests relevan lulus.
- [ ] Benchmark menyediakan baseline dan konfigurasi yang dapat direproduksi.
- [ ] Diagnostics/profiling dapat menjelaskan keputusan compiler/kernel.
- [ ] Dokumentasi dan compatibility matrix diperbarui.

**Status Verified** hanya dapat diberikan setelah semua acceptance criteria terpenuhi dan bukti CI/benchmark direview.

## 7. Target Status TASK_5

| Area | Target akhir | Bukti wajib |
|---|---|---|
| Graph IR | Stable, typed, semantic-safe | IR/schema tests, graph validation |
| Shape/dtype/layout inference | Operator-complete untuk declared support | Inference matrix, negative tests |
| Pass manager | Deterministic dan extensible | Pipeline order, invariants, diagnostics |
| Graph optimization | Correctness-preserving | Differential tests |
| Fusion engine | Legal fusion groups dan executable fused kernels | Fusion parity dan benchmark |
| Kernel lowering | Backend-neutral lowering | Kernel invocation tests |
| CPU specialization | Reference + SIMD/BLAS-aware selection | Dispatch evidence, comparative benchmarks |
| Execution planner | Dependency-aware serial/parallel plan | Scheduler and parity tests |
| Memory planner | Safe liveness and buffer reuse | Peak memory, alias, stress tests |
| Compile cache | Collision-safe, bounded, invalidatable | Cache correctness/concurrency tests |
| Autotuning | Measurement-driven and reproducible | Tuning reports |
| Runtime integration | End-to-end compiled execution | Eager-vs-compiled test suite |
| Diagnostics/profiling | Safe and actionable | Explain-plan/profile artifacts |
| Release readiness | CI-gated and documented | Green CI and compatibility matrix |

## 8. Progress Tracking

Gunakan status berikut:

- **Planned:** belum dikerjakan.
- **In Progress:** implementasi berjalan dan acceptance criteria belum lengkap.
- **Blocked:** menunggu dependency, keputusan desain, atau environment/hardware.
- **Implemented:** kode dan seluruh acceptance criteria fase terpenuhi.
- **Verified:** Implemented dan bukti teknis sudah direview.

| Phase | Status | Evidence / PR |
|---|---|---|
| P5.0 — Audit & Branch Baseline | Planned | — |
| P5.1 — Graph IR & Semantics | Planned | — |
| P5.2 — Inference | Planned | — |
| P5.3 — Pass Manager & Optimization | Planned | — |
| P5.4 — Fusion Engine | Planned | — |
| P5.5 — Kernel Lowering & Selection | Planned | — |
| P5.6 — CPU Kernel Engineering | Planned | — |
| P5.7 — Execution Planner | Planned | — |
| P5.8 — Memory Planning | Planned | — |
| P5.9 — Cache & Autotuning | Planned | — |
| P5.10 — Runtime Integration | Planned | — |
| P5.11 — Correctness & Performance | Planned | — |
| P5.12 — Documentation & Release | Planned | — |

---

## 9. Non-Goals dan Guardrails

- TASK_5 tidak mengganti bahasa atau module path GoTorch.
- TASK_5 tidak menjadikan vendor GPU SDK sebagai dependency wajib core.
- TASK_5 tidak mengimplementasikan semua operator ML sekaligus; operator support harus bertambah melalui registry, contract, tests, dan kernel.
- TASK_5 tidak mewajibkan JIT/native code generation sebelum AOT/template specialization dievaluasi dengan benchmark.
- TASK_5 tidak menyamakan graph fusion dengan kernel fusion yang benar-benar dieksekusi.
- TASK_5 tidak mengklaim distributed/hardware performance; itu mengikuti TASK_2 dan hardware backend task terkait.
- TASK_5 tidak mengubah `main` secara langsung. Semua implementasi dilakukan pada `adhitiad_gpt`, lalu direview dan disinkronkan secara terkontrol.

**Catatan akhir:** Sasaran TASK_5 bukan memperbanyak nama pass atau abstraksi compiler, melainkan membuktikan bahwa GoTorch dapat mengubah graph menjadi kernel execution yang benar, aman, dapat dijelaskan, dan lebih efisien melalui hasil benchmark yang dapat direproduksi.
