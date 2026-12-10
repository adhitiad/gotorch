# Log kegagalan CI — Go CI (2026-12-02)

## Sumber

- Workflow: `Go CI` (`.github/workflows/ci.yml`)
- Run: `46808003595` (push `main`, commit `086caee2cafaeef20c4a23c95860b7508b4d69ea`)
- Perintah inspeksi: `gh run view 46808003595 --json jobs`, `gh run view --job <id> --log-failed`

## Ringkasan hasil job

- Sukses: `test (windows-latest, amd64, true)`, `test (ubuntu-latest, amd64, true)`, `test (ubuntu-24.04-arm, arm64, true)`, semua job `Accelerator contract/fallback tests`, `OpenBLAS performance benchmark (Linux AMD64)`.
- Gagal: `SIMD experiment (windows-latest, amd64)`, `SIMD experiment (ubuntu-latest, amd64)`, `SIMD experiment (ubuntu-24.04-arm, arm64)`.

## Kegagalan 1 — SIMD dispatch compute (bug kode/test assumption)

- **Job terdampak:** semua job SIMD experiment.
- **Paket:** `github.com/adhitiad/gotorch/src/compute`
- **Tes gagal:**
  - `TestDispatchPolicyByDtypeShapeLayout/add_f32_contig`
  - `TestDispatchPolicyByDtypeShapeLayout/add_f64_contig`
  - `TestDispatchRejectsSIMDForSmallWorkload`
- **Gejala log:** `selected kind=2, want 1`; `SIMD selected for small workload (8 elements < simdMinElements=32)`.
- **Klasifikasi:** bug kode/kontrak dispatch. `simdCPUBackend.Supports` mengembalikan true untuk workload kecil, padahal cutoff `simdMinElements` hanya diterapkan di `Execute`. Registry memilih backend SIMD, sehingga tes kebijakan dispatch gagal.
- **Reproducer lokal:**
  - `GOEXPERIMENT=simd go test ./src/compute -run 'TestDispatchPolicyByDtypeShapeLayout|TestDispatchRejectsSIMDForSmallWorkload' -count=1 -v`
- **Tindakan:** `src/compute/simd_backend.go` diperbarui agar `Supports` menolak workload `< simdMinElements`. Tes reproducer lulus lokal setelah perbaikan.

## Kegagalan 2 — Distributed multiprocess timeout (perlu investigasi Linux ARM64)

- **Job terdampak:** `SIMD experiment (ubuntu-24.04-arm, arm64)` saja.
- **Paket:** `github.com/adhitiad/gotorch/src/distributed`
- **Tes gagal:** `TestMultiProcessNetworkCollectives/workers=3` dengan subproses `TestMPWorkerProcess` timeout.
- **Gejala log:** `all-reduce step 1: collective all_reduce receive: context deadline exceeded`; `broadcast step 1: collective broadcast ack receive: context deadline exceeded`; timeout 30s.
- **Klasifikasi sementara:** belum terbukti lingkungan/toolchain murni; kemungkinan flakiness timing/load atau bug sinkronisasi multiproses yang lebih mudah muncul pada Linux ARM64 + job SIMD. Bukan kegagalan race detector.
- **Reproducer yang disarankan:** jalankan di Linux ARM64 runner/host: `GOEXPERIMENT=simd go test ./src/distributed -run TestMultiProcessNetworkCollectives -count=1 -v`.
- **Investigasi:** error `sequence 6 is ahead of 4` berasal dari `src/distributed/network_collective_engine.go` (`nextMessage`) yang hanya mengizinkan lookahead 1 sequence. Pada multi-peer, pesan sequence lebih jauh dapat tiba lebih dulu; batas 1 terlalu ketat.
- **Tindakan:** jendela lookahead dibesarkan menjadi bounded (`max(16, worldSize*4)`) dengan komentar kontrak diperbarui. `go test ./src/distributed -count=1` lulus lokal; verifikasi akhir tetap perlu CI Linux ARM64.

## Catatan

- Race test Linux ARM64 (`go test -race ./...` pada job `test (ubuntu-24.04-arm, arm64, true)`) lulus pada run yang sama; tidak ada dasar untuk exclusion teknis race ARM64.
