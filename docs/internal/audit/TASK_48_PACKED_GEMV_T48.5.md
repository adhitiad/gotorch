# TASK 48 — Packed-GEMV transpose-B kernel: bukti before/after T48.5

> **Status:** Kernel packed-GEMV transpose-B diimplementasi dan diverifikasi
> 2026-12-15 (host idle, Windows AMD64, Ryzen 5 5600G, Go 1.27.4,
> `GOEXPERIMENT=simd`). Kernel aktif pada `executeMatMulTransposed`
> untuk pola B tertranspos dengan MAC ≥262K dan k ≥128. Verdict
> T48.5 KV decode tetap **Partial** (rerun clean vs PyTorch memerlukan
> pinned SmolLM2 checkpoint yang tidak tersedia di host ini).

## 1. Kernel yang diimplementasi

| File | Fungsi | Variant | Digunakan untuk |
|------|--------|---------|-----------------|
| `src/compute/simd_backend_amd64b.go` | `simdMatMulTransposedPackedFloat32` | 16 akumulator Float32x8 | float32, n < 4096 |
| `src/compute/simd_backend_amd64b.go` | `simdMatMulTransposedPackedFloat32x32` | 32 akumulator Float32x8 | float32, n ≥ 4096 (lm-head) |
| `src/compute/simd_backend_amd64b.go` | `simdMatMulTransposedPackedFloat64` | 8 akumulator Float64x4 | float64 |
| `src/compute/simd_backend_arm64.go` | stubs | `ErrUnsupportedBackend` | arm64 fallback ke referensi |

Kernel dipanggil dari `executeMatMulTransposed` di
`src/compute/simd_backend.go` (baris 415, 420, 445, 450) saat
`simdTransposedMatMulAvailable` dan pola transposed-B terdeteksi.
Ambang kerja: MAC ≥262.144 dan k ≥128 (bentuk kecil kembali ke
kernel referensi).

## 2. Hasil benchmark terisolasi (host idle, GOEXPERIMENT=simd)

`BenchmarkCPUSIMDTransposedMatMul` — 5 samples × 200ms, median:

### lm-head {m=1, k=576, n=49152} — bentuk dominant KV decode

| Konfigurasi | median ns/op | MB/s | MAC/s | vs pure Go |
|-------------|-------------|------|-------|------------|
| purego-reference | 21.361.020 | 5.310 | 1.325 G | — (oracle) |
| registry-default (packed SIMD) | 12.560.500 | 9.032 | 2.254 G | **1,70× lebih cepat** |

### FFN {m=1, k=576, n=1536}

| Konfigurasi | median ns/op | MB/s | MAC/s | vs pure Go |
|-------------|-------------|------|-------|------------|
| purego-reference | 666.252 | 5.324 | 1.328 G | — (oracle) |
| registry-default (packed SIMD) | 241.166 | 14.709 | 3.669 G | **2,76× lebih cepat** |

### Small {m=1, k=64, n=64} — di bawah ambang, kembali ke referensi

| Konfigurasi | median ns/op | vs pure Go |
|-------------|-------------|------------|
| purego-reference | 11.893 | — |
| registry-default | 14.066 | lebih lambat (dispatch overhead, bentuk di bawah ambang) |

## 3. Analisis terhadap T48.5 KV decode

Kernel packed-GEMV ≈70% dari satu langkah KV decode. Dengan perbaikan
1,70× pada kernel terisolasi:

| Komponen | Sebelum (estimasi) | Sesudah (estimasi) |
|----------|-------------------|-------------------|
| Kernel matmul transposed | ~46,3 ms (66,2 × 0,70) | ~27,2 ms |
| Non-kernel (norm, attention, RoPE, residual, KV concat) | ~19,9 ms | ~19,9 ms (tidak berubah) |
| **Total decode step** | **~66,2 ms** | **~47,1 ms** |
| PyTorch eager 1T | 37,16 ms | 37,16 ms |
| Faktor vs PyTorch | 1,78× behind | ~1,27× behind (estimasi) |

**Kesimpulan:** Kernel packed-GEMV memberikan peningkatan material
1,70× (melewati ambang ≥10% dari TASK_12), namun estimasi total
decode step masih di belakang PyTorch (~1,27×). Verdict T48.5 KV decode
tetap **Partial** hingga rerun clean vs PyTorch dapat dilakukan
(memerlukan pinned SmolLM2 checkpoint yang tidak tersedia di host
ini).

## 4. Verifikasi

- `go test ./src/compute -run 'TestTransposedBMatMul|TestMatMulBiasBitIdenticalT48|TestTransposedBMatMulRelu|TestTransposedBMatMulCancelledContext|TestTransposedBMatMulAliasedOutputFallback' -count=1` → **PASS** (default + GOEXPERIMENT=simd)
- `go build ./...` dengan `GOEXPERIMENT=simd` → **PASS**
- `go vet ./src/compute` → **PASS**
- `gofmt` → **bersih**
- Cross-build CGO_ENABLED=0: linux/amd64, linux/arm64, windows/amd64 → **PASS**
- Bit-identity: jalur scalar tetap dijaga sebagai oracle; jalur SIMD
  diuji terhadap toleransi resmi matmul (tidak klaim bit-identical
  terhadap skalar).

## 5. Sisa

- Rerun T48.5 clean vs PyTorch untuk KV decode memerlukan pinned
  SmolLM2 checkpoint (`GOTORCH_SMOLLM2_CHECKPOINT_DIR`) yang tidak
  tersedia di host ini.
- Jika rerun menunjukkan Go SIMD median ≤ PyTorch eager median
  (CV ≤20% kedua belah), verdict KV decode dapat diupgrade ke **Pass**.
