# TASK_4 Memory Baseline (T4.8.1)

Tanggal: 2026-03-11

Metadata pengukuran:
- Workload: `BenchmarkTensorAllocation|BenchmarkTensorViewCreation|BenchmarkTensorIndexing|BenchmarkTensorCopy|BenchmarkCPUElementwise$|BenchmarkCPUMatMulReference$|BenchmarkCPUReduction$` (tensor/compute) dan `GOTORCH_STRESS_ITERATIONS=200` untuk stress ownership.
- Hardware: AMD Ryzen 5 5600G (12 logical core), Windows AMD64.
- Go version: go1.27.4 windows/amd64.
- Backend: `purego-reference` (CPU reference). Jalur optimasi tidak aktif: tanpa `GOEXPERIMENT=simd` (SIMD) dan tanpa tag `gotorch_blas` (OpenBLAS).
- Build tags: tidak ada untuk baseline; tag `stress` hanya untuk stress test memory.
- Precision: float32 sesuai nama benchmark; akumulasi internal reference adalah float64.
- Thread policy: `ReferenceCPUBackend` workers=1 (serial); suffix `-12` pada nama benchmark adalah GOMAXPROCS default mesin, bukan konfigurasi worker backend.

Perintah:
`go test -run '^$' -bench 'BenchmarkTensorAllocation|BenchmarkTensorViewCreation|BenchmarkTensorIndexing|BenchmarkTensorCopy|BenchmarkCPUElementwise$|BenchmarkCPUMatMulReference$|BenchmarkCPUReduction$' -benchmem ./src/tensor ./src/compute`

## Tensor (allocs/bytes/op)
- BenchmarkTensorAllocation-12: 20821 ns/op, 65889 B/op, 11 allocs/op, peak-heap-bytes 4775936
- BenchmarkTensorViewCreation-12: 11907 ns/op, 352 B/op, 13 allocs/op
- BenchmarkTensorIndexing-12: 11732 ns/op, 112 B/op, 7 allocs/op
- BenchmarkTensorCopy-12: 55944 ns/op, 131673 B/op, 24 allocs/op

## Compute (contoh baseline)
- CPUElementwise add float32 contiguous n=256: 40412 ns/op, 592 B/op, 26 allocs/op
- CPUElementwise add float32 contiguous n=65536: 8398883 ns/op, 592 B/op, 26 allocs/op
- CPUMatMulReference float32 contiguous n=32: 1333009 ns/op, 41824 B/op, 3094 allocs/op
- CPUMatMulReference float32 contiguous n=64: 9912164 ns/op, 164960 B/op, 12310 allocs/op
- CPUReduction sum float32 n=65536: 2454627 ns/op, 64 B/op, 7 allocs/op

## Catatan
- Ini baseline awal; belum ada klaim perbaikan alokasi.
- T4.8.2/T4.8.3 perlu perubahan terukur dan aman (lifetime/alias/ownership).

## T4.8.2 allocation reduction (2026-12-05)

Perbaikan: `executeMatMul` dan `executeReduceAxes` memanggil `Metadata.Shape().Dims()`/`Metadata.Strides()` di dalam loop per-elemen, sehingga setiap elemen output menyalin slice metadata. Keduanya sekarang di-hoist keluar loop dan menulis lewat `writeFloatAt` dengan `encodeFloat`.

Perintah: `go test -run '^$' -bench 'BenchmarkCPUMatMulReference$' -benchmem -count=3 ./src/compute` (Windows AMD64, go1.27.4, Ryzen 5 5600G, backend reference, tanpa build tag).

| Kasus | Sebelum | Sesudah |
| --- | --- | --- |
| matmul float64 strided n=32 | 41.824 B/op, 3094 allocs/op, ~1,33-1,37 ms/op | 928 B/op, 24 allocs/op, ~1,28-1,31 ms/op |
| matmul float64 strided n=64 | 164.961 B/op, 12.310 allocs/op, ~9,9-10,2 ms/op | 1.184 B/op, 24 allocs/op, ~10,0-10,2 ms/op |

Autograd broadcast (baseline baru, tanpa klaim perbaikan): `BenchmarkBroadcastBinaryAdd` 1.053.501 B/op, 42 allocs/op dan `BenchmarkReduceGradientTo` 529.064 B/op, 33 allocs/op. Profil menunjukkan slice koordinat per-elemen tidak lolos ke heap (escape analysis menaruhnya di stack), jadi tidak ada pengurangan alokasi yang diklaim untuk jalur ini.

## Memory accounting contract (T4.8.4, package `src/memory`)
- PoolStats: `AllocatedBytes` (allocated total live+cached), `ActiveBytes` (active/in-use), `CachedBytes` (cached/reserved reusable), `PeakBytes` (peak allocated), `Reuses` (reused), `Releases` (release operations), plus buffer counters/rejected/closed.
- ArenaStats: `Capacity` (reserved capacity), `Used` (bumped/occupied), `ActiveBytes` (active), `PeakActiveBytes` (peak active), `Active` (active handles), allocations/resets/closed.
- WorkspaceStats: agregat arena (`Capacity/Used/ActiveBytes`).
- Safety: release/refcount, reset/close ditolak saat handle hidup (arena/workspace), pool close melepas cache tapi tidak memalsukan handle aktif.

## Evidence paket memory
- `go test ./src/memory` PASS (arena/pool/workspace/stress tests ada di package).

## T4.10 evidence (2026-03-11)
- Stress (ownership/buffer reuse): `$env:GOTORCH_STRESS_ITERATIONS='200'; go test -tags stress ./src/memory -run TestStress -count=1` PASS.
- Benchmark latency/throughput/allocs/bytes/op/memory peak/scaling sample:
  - `BenchmarkCPUElementwise/purego-reference/add/float32/contiguous/n=65536` 7588070 ns/op, 103.64 MB/s, 8636731 elem/s, 3235840 peak-heap-bytes, 592 B/op, 26 allocs/op
  - `BenchmarkCPUWorkerScaling/matmul/float32/purego-reference/workers=1` 75739087 ns/op, 2.60 MB/s, 4456448 peak-heap-bytes, 656994 B/op, 49174 allocs/op
  - workers=2: 87819436 ns/op, 2.24 MB/s; workers=4: 88968338 ns/op, 2.21 MB/s (sample ini menunjukkan tidak ada scaling positif pada kasus/reference ini; bukan klaim optimasi).
