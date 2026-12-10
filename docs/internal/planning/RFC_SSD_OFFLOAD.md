# RFC: CPU Fallback dan SSD-Assisted Memory Tiering

> **Status:** Draft / kontrak awal. Belum diimplementasikan sebagai fitur produksi.
> **Tanggal:** 2026-12-04
> **Cakupan:** kebijakan fallback accelerator -> CPU, deteksi resource runtime, desain offload SSD bertahap.

## 1. Masalah

Saat GPU/TPU/NPU tidak tersedia atau tidak didukung, eksekusi harus fallback ke CPU secara eksplisit. Saat RAM tidak cukup, sistem perlu opsi bantuan penyimpanan sekunder (SSD) dengan batas yang jelas, bukan perilaku diam-diam yang merusak correctness atau keausan SSD.

## 2. Status saat ini

- `src/platform/resource.go` menyediakan `DetectResources` (CPU logical cores, RAM total/free, disk free path) dan kontrak `ExecutionTargetPolicy.Resolve`.
- Belum ada implementasi spill/offload tensor ke SSD.
- Hardware examples tetap hanya untuk perangkat yang benar-benar didukung.

## 3. Kontrak fallback (langkah 1-2)

`ExecutionTargetPolicy`:
- `PreferAccelerator=true`: pilih accelerator hanya jika `available && supported`.
- Jika tidak tersedia/unsupported dan `AllowCPUFallback=true`: pilih CPU dengan `FallbackReason` eksplisit.
- Jika `AllowCPUFallback=false`: kembalikan error `ErrUnsupportedBackend`.

`ResourceSnapshot` digunakan untuk keputusan operasional (mis. izinkan spill, pilih mode batch lebih kecil), bukan klaim performa.

## 4. Desain offload SSD (bertahap)

### Fase A — Read-only mmap (prioritas pertama)
- Target: weight/checkpoint read-only yang besar.
- Mekanisme: memory-mapped file, akses read-only, lifecycle eksplisit.
- Tidak ada penulisan data sensitif ke file spill tanpa kebijakan.

### Fase B — Spill read-write opsional (setelah A stabil)
- Target: aktivasi/KV-cache/temporary tensor yang dapat direkonstruksi atau ditulis aman.
- Mekanisme: file spill terbatas, page/block eviction, checksum opsional.
- Harus ada batas ukuran, direktori yang diizinkan, dan pembersihan saat Close/error.

## 5. Batas dan guardrail

- **Portabilitas:** Windows AMD64 primary; Linux AMD64/ARM64 compatibility. Perilaku mmap/flush/lock diuji per OS.
- **Keamanan:** data spill bisa sensitif; butuh opsi zeroization/enkripsi sebelum fase write-spill produksi. Jangan spill secara default untuk data sensitif.
- **Performa:** SSD bukan RAM; latency lebih tinggi. Offload harus opt-in dan terukur.
- **Keausan SSD:** batasi write spill, ukuran file, dan frekuensi flush; metrik wajib.
- **Correctness:** fallback/offload tidak boleh mengubah hasil numerik secara diam-diam; jika presisi/mode berubah, harus eksplisit.
- **Resource limits:** `MaxSpillBytes`, `MinRAMFreeBytes`, `SpillDir`, timeout/cancel pada IO.

## 6. Tes yang diperlukan sebelum implementasi produksi

- Unit: deteksi resource, policy resolve, batas konfigurasi, error path.
- Integration: mmap read-only weights, spill write/read roundtrip, cleanup on error/cancel.
- Portability: Windows/Linux path, file lock/permission, long path.
- Failure injection: disk penuh, permission denied, corrupted spill, partial write, process crash recovery (jika klaim resume).
- Benchmark: throughput/latency vs RAM-only, overhead open/read/flush.

## 7. Langkah implementasi bertahap

1. ✅ Kontrak deteksi resource + `ExecutionTargetPolicy` (kode kecil, teruji).
2. RFC/desain ini disetujui.
3. Implementasi Fase A (read-only mmap) dengan batas dan tes.
4. Evaluasi benchmark/wear; putuskan Fase B.
5. Hardware examples tetap hanya untuk perangkat yang benar-benar didukung.