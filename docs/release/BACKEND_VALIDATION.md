# Validasi Backend: Pure Go, SIMD, OpenBLAS, Accelerator — T25.4.5

> **Status:** Audit dan bukti per 9 Desember 2026 (T25.4.5). Dokumen ini adalah laporan validasi, bukan klaim kesiapan produksi. Lihat juga [PLATFORM_COMPATIBILITY.md](PLATFORM_COMPATIBILITY.md) dan matriks kemampuan di [API_STABILITY.md](../public/guides/API_STABILITY.md).

## 1. Ringkasan posisi

| Jalur | Status | Peran |
|---|---|---|
| Pure Go CPU | Wajib, didukung | Satu-satunya jalur yang selalu tersedia; menjadi referensi kebenaran untuk semua jalur teroptimasi |
| SIMD (`GOEXPERIMENT=simd`) | Eksperimental, opsional | Akselerasi terbatas pada operasi tertentu; tidak pernah menjadi syarat build atau runtime |
| OpenBLAS (`-tags=gotorch_blas`) | Opsional | Pemuatan library runtime oleh deployment; cakupan operasi terbatas dan terdokumentasi per operasi |
| GPU/TPU/NPU | Eksperimental (kontrak/referensi) | Tidak ada eksekusi kernel perangkat fisik yang diklaim; kehadiran paket bukan bukti dukungan perangkat keras |

Berhasil dikompilasi tidak pernah diperlakukan sebagai bukti production-ready untuk jalur mana pun di atas. Tiap jalur dinilai dari pengujian fungsional, diferensial numerik terhadap Pure Go, cakupan CI native, dan — hanya bila diklaim — benchmark yang dapat direproduksi.

## 2. Pure Go CPU backend

- Seluruh operasi inti memiliki implementasi Pure Go yang menjadi oracle: suite test berjalan tanpa build tag dan tanpa `GOEXPERIMENT`, dengan `CGO_ENABLED=0`, pada ketiga platform resmi.
- Pemilih backend melakukan validasi kemampuan (dtype, layout, kapabilitas CPU terdeteksi saat runtime) sebelum memakai jalur teroptimasi apa pun; ketidaksesuaian berakhir pada fallback referensi eksplisit atau error tidak-didukung yang deterministik, tidak pernah dispatch diam-diam ke backend tak kompatibel.
- Deteksi fitur CPU dilakukan dengan aman saat runtime (paket machine/cpuinfo dan `golang.org/x/sys`); tidak ada asumsi bahwa host mendukung instruksi SIMD tertentu. Suite module sendiri mensyaratkan `machine.Check()` lulus sebelum test berjalan.

## 3. SIMD

Batasan yang dinyatakan apa adanya:

- Build eksperimental: memerlukan `GOEXPERIMENT=simd` pada saat kompilasi. Tanpa itu, binary yang sama memakai jalur skalar.
- Cakupan saat ini terbatas pada operasi elemen tertentu (add/subtract/multiply pada float32/float64 kontigu) sesuai matriks di TASK_25; bukan akselerasi umum untuk semua operasi tensor.
- Arsitektur yang teruji di CI: AMD64 dan ARM64 pada ketiga platform resmi (job `simd` di Go CI dan workflow rilis). Di luar itu tidak ada klaim.

Validasi yang dijalankan:

- Test diferensial SIMD vs Pure Go dalam suite `src/compute` (termasuk job `simd` pada Windows AMD64, Linux AMD64, Linux ARM64) — contoh lokal 9 Desember 2026: `GOEXPERIMENT=simd go test ./src/compute/ ./src/inspect/` lulus.
- Test pemilihan dispatch menegaskan hasil semantik stabil lintas backend (bukan urutan backend-spesifik) — perbaikan T25.0 yang menutup kegagalan historis `TestDispatchSupportedOperationSelectsReference`.
- Lingkungan tanpa SIMD tervalidasi oleh seluruh suite biasa tanpa `GOEXPERIMENT`: jalur yang sama, hasil yang sama, toleransi yang sama.

Toleransi numerik mengikuti aturan pengujian repository: perbandingan memakai toleransi absolut dan relatif spesifik operasi terhadap referensi Pure Go, bukan epsilon universal. Angka benchmark, bila dikutip di tempat lain, tidak menjadi bukti kebenaran numerik.

## 4. OpenBLAS

- Build tag `gotorch_blas`; library dimuat saat runtime (purego), bukan ditautkan pada saat build inti. CI memverifikasi kompilasi dengan dan tanpa CGo, test suite pada konfigurasi BLAS, dan benchmark GEMM terisolasi dengan library terinstal (job `openblas-bench`, Linux AMD64).
- Kegagalan memuat library bersifat eksplisit pada jalur BLAS; jalur Pure Go tidak terpengaruh.
- Koordinasi thread Go dengan thread BLAS mengikuti batas yang terdokumentasi di panduan CPU compute; tidak ada mutasi diam-diam pada `GOMAXPROCS`.

## 5. Accelerator (GPU/TPU/NPU)

- Paket-paket ini adalah permukaan kontrak dan kernel referensi pada buffer host: discovery, kemampuan, placement, dan kebijakan presisi. Tidak ada runtime vendor (CUDA, DirectML, Metal, ROCm, Vulkan, TPU/NPU SDK) yang dimuat atau di-probe oleh build inti.
- CI `accel-contract` menjalankan test kontrak ketiga paket pada ketiga platform native dengan build tag masing-masing (`gotorch_gpu`, `gotorch_tpu`, `gotorch_npu`) tanpa perangkat keras.
- Karena tidak ada eksekusi fisik, tidak ada klaim throughput perangkat; angka GPU yang pernah tercatat mendeskripsikan penyalinan byte host, bukan throughput GPU. Status ketiganya tetap Experimental.

## 6. Bukti per jalur (ringkasan)

| Jalur | Platform | Bukti |
|---|---|---|
| Pure Go | Windows AMD64, Linux AMD64 (+race), Linux ARM64 | Go CI `48267622435` pada `030aaf6`; verifier lokal preflight lulus |
| SIMD | Ketiga platform di atas | Job `simd` pada run yang sama, sukses; spot-test lokal `src/compute` + `src/inspect` dengan `GOEXPERIMENT=simd`, sukses |
| OpenBLAS | Linux AMD64 (bench), kompilasi semua platform | Job `openblas-bench` sukses pada run yang sama; vet lokal `-tags=gotorch_blas` sukses |
| Accelerator contract | Ketiga platform | Job `accel-contract` sukses pada run yang sama |

Batasan bukti yang dinyatakan: bukti di atas adalah bukti kompatibilitas dan kebenaran fungsional/numerik dalam cakupan operasi yang teruji pada platform CI tersebut. Ia bukan kualifikasi multi-host, bukan pengukuran kinerja lintas platform yang sebanding, dan bukan bukti kesiapan produksi untuk jalur eksperimental mana pun.
