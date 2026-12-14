# TASK 48 — Packed-GEMV transpose-B kernel plan

## Goal

Menyamai (atau mendekati) PyTorch eager pada KV decode step SmolLM2-135M (1 thread) dengan membangun kernel packed-GEMV transpose-B di `src/compute` yang meningkatkan throughput streaming memori dari ~11 GB/s (dot-product saat ini) ke arah ~27 GB/s (oneDNN PyTorch), sehingga verdict T48.5 berubah dari Partial (1,78× di belakang) menjadi Pass (≤ PyTorch median).

## Roadmap phase

TASK_48 (T48.5 re-qualification lane), owner-approved scope.

## Current behavior

- `simdMatMulTransposedFloat32/64` di `simd_backend_amd64a.go`: dot-product per elemen output, delapan akumulator parsial (f32) / empat (f64), tanpa cache blocking / register blocking / prefetch. Throughput terukur ~9,76 GB/s pada bentuk lm-head `{1,576,49152}` di host lokal.
- T48.5 audit: kernel ini ≈70% dari satu langkah KV decode; Go SIMD 66,2–66,4 ms vs PyTorch 37,16–37,42 ms (1,78× di belakang).
- Dead ends tercatat: OpenBLAS `sgemv` transposed cocok kecepatan tapi error ~3× PyTorch (tidak diadopsi); `sgemm` m=1 3–4× lebih lambat.

## Proposed behavior

Kernel baru `simcPackedGEMVTransposedFloat32` (dan pasangan f64 jika diperlukan) di `src/compute`:
- Baca bobot B (storage contiguous [n,k] sebagai view tertranspos) dalam blok-cache terblokir agar blok berat muat L1/L2 dan dipakai ulang untuk banyak kolom output.
- Empat akumulator register terpisah per blok, epilog bias + relu dalam float64 sebelum pembulatan akhir (bit-identical pada skalar path tetap dipin sebagai oracle; SIMD path diuji toleransi resmi matmul).
- Fallback otomatis ke kernel dot-product esistensi saat ukuran di bawah ambang atau pola tidak cocok.
- Tidak ada paket `src/` baru; hanya file yang ada di `src/compute/**`.

## Package/API changes

Tidak ada perubahan API publik. Hanya penambahan fungsi internal di paket `compute` dan pemilihan registry yang sudah ada (`simdTransposedMatMulAvailable` / `executeMatMulTransposed`).

## Files affected

- `src/compute/simd_backend_amd64a.go` — kernel packed-GEMV transpose-B baru (amd64, GOEXPERIMENT=simd).
- `src/compute/simd_backend_arm64.go` — stub `ErrUnsupportedBackend` untuk arm64 (tidak diimplementasikan).
- `src/compute/simd_backend.go` — pemilihan kernel baru di `executeMatMulTransposed` bila ukuran ≥ ambang.
- `src/compute/simd_backend_disabled.go` — tidak berubah (kembalikan nil seperti sekarang).
- Tes baru di `src/compute/staged_matmul_transposed_test.go` atau berkas tes terpisah: differential vs Pure Go, ukuran beragam, tail ganjil, overlap/aliasing fallback, konkurensi.
- `docs/internal/audit/TASK_48_PACKED_GEMV_T48.5.md` — bukti before/after kernel terisolasi.
- `docs/internal/audit/TASK_48_KV_T48.5.md` — diperbarui setelah rerun clean T48.5 vs PyTorch.

## Test plan

- Differential test vs Pure Go reference: bentuk `{1,576,1536}`, `{1,576,49152}`, tail ganjil, misaligned, non-direct storage, concurrent use.
- Bit-identical di jalur skalar (oracle tetap dipin); jalur SIMD diuji toleransi resmi matmul.
- Fallback saat output beralias input atau ukuran di bawah ambang.
- `go test ./src/compute/... -count=1` PASS (default, GOEXPERIMENT=simd, -tags=gotorch_blas).
- `go vet`, `gofmt` bersih; cross-build linux/amd64, linux/arm64, windows/amd64 PASS.

## Benchmark plan

- `BenchmarkCPUSIMDTransposedMatMul` bentuk lm-head `{1,576,49152}` dan FFN `{1,576,1536}`: before vs after, ≥10% material before/after evidence (TASK_12).
- UKuran blok-cache dan jumlah akunulator disesuaikan berdasarkan hasil profil terisolasi, tidak spekulasi.

## Platform impact

- amd64 GOEXPERIMENT=simd: kernel aktif.
- arm64 / non-simd: fallback referensi scalar (tidak berubah).
- OpenBLAS: tidak diubah; tetap backend terpisah.

## Security and concurrency risks

- Kernel memanggil `ctx.Err()` pada batas aman (per baris/blok).
- Tidak ada buffer yang dipertahankan melintasi langkah (per `.agent/rules/02-tensor-memory.md`).
- `parallelFor` tetap digunakan; goroutine terbatas oleh `m` (baris output), tidak unbounded.

## Acceptance criteria

- Kernel terisolasi: throughput lm-head ≥10% lebih cepat dari dot-product existens (bukti before/after).
- T48.5 rerun clean vs PyTorch: Go SIMD median ≤ PyTorch eager median, CV ≤20% kedua belah → **Pass**. Jika belum, dicatat Partial dengan faktor terukur.
- Semua gerbang paritas (token, top-logit, KV-vs-full-forward) tetap lulus.
- Tidak ada regresi kualitas numerik vs referensi skalar.
