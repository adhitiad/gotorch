# TASK_49 — Review Akhir: Keamanan, API, Ownership, Cancellation, Portability, Release Docs

> **Status:** Self-review internal selesai 2026-12-18. Ini bukti reviewer-internal untuk
> butir DoD T49; sign-off owner tetap gate acceptance terpisah (bandingkan T49.0).

## 1. Keamanan

- Tidak ada deserialisasi pickle di core: `.pt/.pth/.pkl/.ckpt/.bin` tetap ditolak/diisolasi
  (`pytorch_boundary.go`). Tidak ada format file baru yang ditambahkan.
- Parser input tak-terpercaya berbatas dan di-fuzz; job CI `fuzz-smoke` kini menjalankan
  sepuluh target kritis (interop, distributed, quantization, tensor, compute, storage).
- Packed kernel memvalidasi bit width, packing, group, bentuk, dan layout sebelum decode;
  varian di luar subset ditolak eksplisit.
- Compiled cache bundle diperlakukan untrusted: ukuran berbatas, checksum diverifikasi,
  `UnmarshalIR` lalu fingerprint dihitung ulang; plan eksekusi tidak pernah dimuat.
- Compile cache default berbatas (64 MiB / 1024 entri); staging dibatasi `stagedMaxElements`.

## 2. Kompatibilitas API

- Penambahan publik bersifat aditif (mis. `DispatchDecision.FallbackReason`,
  `PlanExplanation.SpecializationKey`, `SnapshotResidency`, `PackedMatVecWeight`,
  `ModelBuildOptions.PackedQuantizedWeights`, `Registry.Tracer`, `Config.Tracer`,
  stage `kernel`/`transfer`/`response`).
- Satu perubahan perilaku disengaja dan terdokumentasi: `NewCompileCache(<=0)` memakai
  default berbatas; `NewUnboundedCompileCache()` eksplisit untuk perilaku lama.
- Tidak ada signature lama yang diubah/dihapus; gate `api-compat` berjalan di PR.

## 3. Ownership/lifetime

- Bobot packed inference-only (bukan `nn.Parameter`), input borrowed per panggilan,
  output dimiliki pemanggil.
- Buffer staging/span hanya berlaku selama panggilan sinkron.
- KV per stream dan transaksional pada error; `stepState` menutup cache di semua jalur.
- Eviction materialisasi hanya menyentuh entry idle; sesi aktif tidak pernah disentuh (R3).

## 4. Cancellation

- Kontrak `parallelFor` didokumentasikan dan diuji (ctx batal ⇒ error konteks; panic
  tidak di-recover; subprocess test untuk crash worker).
- `ForwardWithKV` tidak menerima `context.Context` ⇒ cancellation **tidak berlaku** di
  jalur itu; dinyatakan, bukan diklaim.
- Scheduler iteration menyelesaikan request aktif saat Stop dan mengisolasi pembatalan
  satu request dari sibling (`TestIterationStepsCancellationIsolatesSiblings`).
- Streaming generation punya tes cancel/partial error yang ada.

## 5. Portability

- Windows AMD64 dan Linux AMD64 primer; Linux ARM64 compatibility. Ketiganya lewat native CI (race hanya Linux).
- Jalur SIMD diisolasi build tag dengan fallback scalar wajib; matriks platform
  resident/mmap dipin (`TestResidentBytesPlatformContract`).

## 6. Release documentation

- Tidak ada perubahan identitas rilis/versi/tag oleh TASK_49.
- `CPU_BACKEND.md`, `COMPILER.md`, `SERVING_API.md`, `MODEL_INTEROP.md` diperluas;
  `KNOWN_LIMITATIONS.md` diperbarui aditif; `PERFORMANCE_BASELINES.md` menerima bagian
  aditif tanpa mengubah angka historis.

## 7. Kesimpulan

Keenam dimensi memiliki bukti internal dan tidak ada temuan material yang menghalangi.
Item DoD yang masih terbuka (format/quantization per-producer, native CI final scope)
tetap dicatat terpisah dan tidak ditutup oleh dokumen ini.
