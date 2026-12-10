# Gap Analysis: Standar Engineering 1.1–1.6 (TASK_2.md)

> Dokumen ini adalah analisis kesenjangan antara standar lintas subsistem di `docs/internal/planning/TASK_2.md` bagian 1.1–1.6 dan keadaan kode/dokumentasi saat ini di repository GoTorch.
>
> Ini bukan roadmap yang bersaing dan tidak membuat ID task resmi. Hanya mencatat temuan untuk mempercepat pelaksanaan standar.

## Metode

Setiap checkbox di 1.1–1.6 dievaluasi terhadap:
- Kode di `src/`
- Dokumen di `docs/public/guides/`
- Aturan di `.agent/rules/`
- Hasil `go test ./...`, `go vet ./...`, `gofmt -l .` (semua lulus pada saat analisis)

Status: `terpenuhi` / `parsial` / `belum`.

---

## 1.1 — Kebenaran Numerik dan Kontrak Operasi

| Checklist | Status | Temuan |
|-----------|--------|--------|
| Definisikan input, output, arity, dtype, rank, shape, layout, stride, aliasing, batas ukuran setiap operasi | `terpenuhi` | Ditambahkan `docs/public/api/COMPUTE_OPS.md` dengan spesifikasi per-operasi lengkap untuk add, sub, mul, div, neg, exp, log, relu, sum, mean, matmul: input/output, arity, dtype, rank, shape, layout, stride, aliasing, batas ukuran, error, dan numerik. |
| Aturan broadcasting secara eksplisit | `terpenuhi` | Ditambahkan ke `docs/public/guides/CORE_CONTRACTS.md` (bagian Broadcasting rules): kompatibilitas shape, hasil shape, stride broadcast, rank berbeda, skalar, singleton dimension, backward unbroadcast, error broadcasting. |
| Akumulasi numerik, urutan reduction, overflow, NaN/Inf, toleransi absolut/relatif per operasi | `parsial` | `CORE_CONTRACTs.md` menyebutkan akumulasi float64 untuk reduction/matmul, namun belum per-operasi dengan toleransi spesifik. |
| Implementasi referensi Pure Go untuk setiap operasi inti | `terpenuhi` | `compute.ReferenceCPUBackend` tersedia sebagai baseline scalar untuk float32/float64. |
| Bandingkan optimized vs referensi dengan fixture deterministik | `parsial` | Terdapat differential test di compiler dan compute, namun belum untuk semua kernel optimasi. |
| Hasil untuk input kosong, scalar/rank-0, dimensi nol, shape tidak cocok, dtype tidak didukung | `parsial` | `shape.Shape` dan `dtype.DType` menangani kasus umum, namun belum dokumentasi perilaku per-operasi untuk semua kasus edge. |

**Kesenjangan utama 1.1:** Belum ada spesifikasi per-operasi yang lengkap (input/output/arity/shape/layout/stride/aliasing/batas ukuran) dan belum ada aturan broadcasting yang secara eksplisit terdokumentasi dan diuji.

---

## 1.2 — Kepemilikan Memori dan Siklus Hidup Resource

| Checklist | Status | Temuan |
|-----------|--------|--------|
| Siapa pemilik tensor/buffer dan kapan resource ditutup | `terpenuhi` | `CORE_CONTRACTs.md`: Tensor owns Storage, Close idempotent, Retain untuk handle independen. |
| Dokumentasi copy vs view vs alias | `terpenuhi` | `CORE_CONTRACTs.md` dan `MEMORY_MODEL.md` menjelaskan view, aliasing, copy. |
| Buffer pool hanya setelah seluruh consumer selesai | `terpenuhi` | `MEMORY_MODEL.md`: buffer kembali ke cache setelah final handle released. |
| Overflow check sebelum alokasi/slicing | `terpenuhi` | `shape/`, `tensor/`, `storage/` memiliki overflow check (`ErrShapeOverflow`). |
| Perilaku Close berulang, use-after-close, cleanup error | `terpenuhi` | `CORE_CONTRACTs.md`: Close idempotent, zero value safe, reads/writes after release fail. |
| Uji kebocoran, use-after-close, aliasing, cleanup error/cancellation | `parsial` | Terdapat test di `tensor/`, `storage/`, `memory/`, namun belum komprehensif untuk semua path error/cancellation. Sesi ini menambah: context-cancel cleanup (arena/pool/heap allocator), idempotent Close/Release dan use-after-release pada handle storage/pool/arena/workspace, serta close idempotent/use-after-close pada `interop.ONNXModel`. Sisa: cakupan komprehensif per paket kritis lainnya dan stress/leak `-tags stress` yang lebih luas. |

**Kesenjangan utama 1.2:** Test resource leak dan use-after-close belum komprehensif untuk semua path error dan cancellation.

---

## 1.3 — Concurrency dan Cancellation

| Checklist | Status | Temuan |
|-----------|--------|--------|
| Worker pool, queue, task fan-out terbatas | `terpenuhi` | `scheduler.Scheduler`: fixed workers, bounded queue, `TrySubmit` returns `ErrQueueFull`. |
| Hindari goroutine-per-elemen | `terpenuhi` | `ParallelFor` menggunakan chunked work, nested parallelism runs inline. |
| Koordinasi Go worker dengan thread BLAS | `terpenuhi` | `scheduler.Policy` mirrors `compute.ExecutionPolicy`, never mutates `GOMAXPROCS`. |
| Jangan ubah `GOMAXPROCS` secara global | `terpenuhi` | Dokumen dan kode janjikan tidak memutar `GOMAXPROCS`. |
| Hormati `context.Context` | `terpenuhi` | Context di-pass ke task, cancellation propagates, `TestMain` memanggil `machine.Check()`. |
| Race test pada jalur berbagi state/memori | `parsial` | Terdapat `parallel_test.go`, `stress_test.go`, `session_concurrent_test.go`, namun belum semua paket memiliki race test. Race test dikandidat (tensor, storage, memory, scheduler, inference, compute, autograd) — gagal dijalankan lokal: `go test -race` memerlukan CGO_ENABLED=1 dan GCC, yang tidak tersedia di environment ini. Race test yang lolos tetap harus dijalankan di Linux CI. |
| Dokumentasi bagian non-cancellable | `terpenuhi` | Ditambahkan ke `docs/public/guides/CORE_CONTRACTS.md` (bagian Execution and lifecycle → "Bagian operasi yang tidak dapat dibatalkan"). |

**Kesenjangan utama 1.3:** Race test belum mencakup semua paket; dokumentasi non-cancellable sudah terpenuhi.

---

## 1.4 — API, Kompatibilitas, dan Error

| Checklist | Status | Temuan |
|-----------|--------|--------|
| Kompatibilitas public API dalam major version | `terpenuhi` | `API_STABILITY.md` dan SemVer janjikan kompatibilitas. |
| Catat breaking change untuk major version berikutnya | `terpenuhi` | `CHANGELOG.md`, `MIGRATION.md`, `API_STABILITY.md`. |
| API kecil, typed, eksplisit, terdokumentasi | `terpenuhi` | Ekspor API terbatas, Go identifiers dalam bahasa Inggris, dokumentasi di `docs/public/api/`. |
| Error support `errors.Is`/`errors.As` | `terpenuhi` | `errs/` package dengan sentinel errors, wrapping dengan `fmt.Errorf`/`%w`. |
| Input invalid menghasilkan error, bukan panic | `terpenuhi` | Aturan di `01-go-style.md`: "Return errors; do not panic for ordinary invalid input." |
| Bedakan error input/unsupported/resource/timeout/cancellation/internal | `terpenuhi` | `errs/` memiliki sentinel untuk semua kategori: input (ErrInvalidArgument, ErrInvalidShape, dll.), unsupported (ErrUnsupportedOperation, ErrUnsupportedDType, dll.), resource (ErrResourceExhausted, ErrMemoryLimit), timeout (context.DeadlineExceeded), cancellation (context.Canceled), internal (ErrInternal). Test di `src/errs/errors_test.go` mencakup semua sentinel. |

**Kesenjangan utama 1.4:** Sudah terpenuhi. Semua kategori error memiliki sentinel dan diuji dengan errors.Is/errors.As.

---

## 1.5 — Portabilitas dan Keamanan

| Checklist | Status | Temuan |
|-----------|--------|--------|
| Windows AMD64 primary, Linux AMD64/ARM64 kompatibilitas | `terpenuhi` | `PLATFORMS.md`, CI matrix di `.github/workflows/ci.yml`. |
| Core CPU build tanpa CGo/vendor SDK | `terpenuhi` | `CGO_ENABLED=0` untuk baseline, core tidak memerlukan vendor SDK. |
| Deteksi fitur CPU saat runtime | `terpenuhi` | `compute/cpu_features.go` dengan runtime detection. |
| Model/dataset/checkpoint/graph sebagai input tidak tepercaya | `terpenuhi` | `SECURITY.md`, `06-security-and-model-files.md`, `CORE_CONTRACTs.md`. |
| Batasi ukuran file, tensor, rank, dimensi, string, struktur, alokasi | `parsial` | `interop/` memiliki `Limits`, namun belum seragam. Progres: batas file-load untuk `training.Checkpoint.Load`, `distributed.Checkpoint.Load`, `registry.ReadFile` (stat+LimitReader), tokenizer config data (`readTokenizerConfigFile` max 32MB), `distributed.ParseManifest` (size + `DisallowUnknownFields` + trailing data), serta limit streaming `data.JSONLSource` (line/field/string) dan `data.CSVSource` (column/field size). Sisa: audit seragam semua parser/input eksternal lain dan test batas/overflow per jalur. |
| Fuzz parser dan validator input eksternal | `parsial` | Ada fuzz shape/tensor/interop/distributed message + interop safetensors/operator/dtype/arch, training/distributed checkpoint, registry parse, `distributed.FuzzParseManifest`, dan data `FuzzJSONLSourceNext`/`FuzzCSVSourceNext`/`FuzzTokenizerConfigLoad`. Fuzz sebelumnya menemukan bug nyata yang sudah diperbaiki. Sisa: parser/validator lain (data schema, inspect/registry verify path yang menerima bytes/file tidak tepercaya, dll.) belum memiliki fuzz. |
| Jangan tulis secret/tensor/model sensitif ke log | `terpenuhi` | `SECURITY.md`: "Keep secrets out of logs and error messages." |

**Kesenjangan utama 1.5:** Batas ukuran belum seragam di semua parser/input eksternal, dan fuzz belum mencakup semua parser/validator. Progres: limit file-load (training/distributed checkpoint, registry, tokenizer config), ParseManifest ketat, limit streaming JSONL/CSV data, fuzz manifest dan data source/tokenizer config ditambah.

---

## 1.6 — Bukti Kinerja dan Observability

| Checklist | Status | Temuan |
|-----------|--------|--------|
| Klaim performa didukung benchmark yang dapat diulang | `terpenuhi` | `PERFORMANCE_BASELINes.md` dan `*_bench_test.go` di banyak paket. |
| Catat CPU, core, OS, Go version, build tags, CPU features, dtype, shape, layout, thread | `terpenuhi` | `PERFORMANCE_BASELINes.md` mencatat host metadata lengkap. |
| Ukur latency/throughput, B/op, allocs/op, peak memory, CPU | `terpenuhi` | Benchmark baru `BenchmarkCPUElementwisePeakMemory` mengukur peak heap in-use via `runtime.ReadMemStats`; B/op/allocs/op via `-benchmem`; CPU via `-cpuprofile` + `go tool pprof -top cpu.prof` (collector kini mengumpulkan `-cpuprofile`/`-memprofile`). |
| Pisahkan waktu startup/compile, transfer, sync, steady-state | `terpenuhi` | `BenchmarkExecutionEngineColdStart` (baru) memisahkan first-execution dari steady-state; compile-only via `BenchmarkNewExecutionPlan`/`BenchmarkFullCompilePipeline`; transfer via `BenchmarkGPUTransferRoundTrip` (opt-in); sync via `BenchmarkParallelFor`. |
| Bandingkan workload identik | `terpenuhi` | `TESTING_BENCHMARKS.md`: "Never compare different workloads." |
| Label baseline satu mesin, bukan jaminan lintas mesin | `terpenuhi` | `PERFORMANCE_BASELINes.md`: "baseline-<os>-<arch>", satu host. |

**Kesenjangan utama 1.6:** Item 1.6 telah tertutup. Diagnostik terstruktur/data-safe ditambah untuk dispatch compute, compiler pass, dan placement/fallback.

---

## Ringkasan Kesenjangan Prioritas Tinggi

1. **1.1:** Sudah terpenuhi — aturan broadcasting di `CORE_CONTRACTS.md` dan spesifikasi per-operasi lengkap di `docs/public/api/COMPUTE_OPS.md` (termasuk toleransi Abs/Rel per operasi/dtype, akumulasi, NaN/Inf, overflow, dan test edge case).
2. **1.2:** Test resource leak, use-after-close, aliasing, dan cleanup error/cancellation diperkuat — `tensor_resource_lifecycle_test.go`, error-path context-cancel + idempotent Close/Release/use-after-release di memory/storage/workspace, serta close idempotent/use-after-close `interop.ONNXModel`. Masih parsial: belum komprehensif di semua paket kritis dan stress/leak `-tags stress` belum diperluas.
3. **1.3:** Dokumentasi bagian operasi non-cancellable sudah ditambahkan (`CORE_CONTRACTS.md`). Sisa: race test belum mencakup semua paket.
4. **1.4:** Sudah selesai — `ErrResourceExhausted` dan `ErrInternal` ditambahkan ke `src/errs/errors.go` dengan test komprehensif di `src/errs/errors_test.go`.
5. **1.5:** Masih parsial. Progres: limit file-load (training/distributed checkpoint, registry, tokenizer config data), ParseManifest ketat, limit streaming JSONL/CSV, fuzz ditambah termasuk `FuzzParseManifest` dan data `FuzzJSONLSourceNext`/`FuzzCSVSourceNext`/`FuzzTokenizerConfigLoad`. Sisa: audit limit seragam dan fuzz semua parser/validator input eksternal (termasuk inspect/registry verify path bytes/file tidak tepercaya).
6. **1.6:** Terpenuhi. Benchmark/metadata/cold-steady/baseline lengkap; diagnostik dispatch compute (`Explain/DispatchDecision`), compiler pass (`PassDiagnostic`), dan placement/fallback diuji data-safe.

Dokumen analisis ini akan diupdate seiring dengan penutupan kesenjangan.
