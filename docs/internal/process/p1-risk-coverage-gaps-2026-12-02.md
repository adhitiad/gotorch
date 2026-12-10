# P1 — Gap Coverage Berbasis Risiko (2026-12-02)

Snapshot lokal Windows AMD64, Go 1.27.4. Fokus pada risiko, bukan mengejar persentase.

## Risiko Tinggi

| Area | Risiko | Bukti saat ini | Gap / tindakan |
|---|---|---|---|
| Tensor view/index/stride/overflow | Salah offset/OOB/overflow dapat korupsi memori atau hasil salah | `tensor` tests, `p1_audit_test.go`, `p1_fuzz_test.go` (5s, 561k exec, 0 crash), property round-trip reshape/transpose | Tambah fuzz untuk operasi strided/write/read campuran dan aliasing kompleks; audit semua path `RequiredBytes`/offset di luar tensor. |
| Autograd backward/gradien | Gradien salah diam-diam merusak training | `go test ./src/autograd -count=1` lulus; `gradcheck_ops_test.go` mencakup builtin ops float32/float64; checkpoint/custom/detach tests | Tambah gradcheck untuk komposisi op, broadcasting semantik saat didukung, dan failure-injection pada backward custom op. |
| Distributed collective ordering/failure | Deadlock/data race/hasil salah antar proses | Bug sequence lookahead ditemukan dari CI log dan diperbaiki; regresi `TestNetworkCollectiveNextMessageBuffersBoundedLookahead/RejectsTooFarAhead` lulus; distributed tests lulus lokal | Perlu reproduksi/CI Linux ARM64 untuk timeout multiproses; tambah fault-injection (drop/duplicate/reorder/delay) dan stress multi-process. |
| SIMD dispatch/korektif numerik | Backend salah pilih atau hasil numerik berbeda | Bug SIMD small-workload dispatch diperbaiki; `GOEXPERIMENT=simd go test ./src/compute -count=1` lulus; differential tests ada | Tambah differential/fuzz lebih luas untuk ukuran/stride/dtype/layout yang didukung; catat matriks dukungan SIMD secara eksplisit. |
| Untrusted serialization/input | Panic/OOM/corrupt state dari input buruk | Fuzz tests ada untuk tensor/shape/distributed/interop/compiler/training checkpoint; decode path memvalidasi | Audit semua parser/model/checkpoint/network message untuk batas ukuran sebelum alloc; tambah fuzz target untuk jalur yang belum punya. |

## Risiko Sedang

| Area | Risiko | Bukti saat ini | Gap / tindakan |
|---|---|---|---|
| NN/training determinisme & konvergensi | Hasil tidak reproducible/regresi numerik | `go test ./src/nn ./src/optim ./src/training -count=1` lulus; seed/config/checkpoint ada | Tambah test e2e deterministik kecil dengan expected loss/weights toleransi ketat dan CI evidence. |
| Memory ownership/reuse/pool | Leak/use-after-close/race | storage 77.9%, memory tests ada, tensor lifecycle tests ada | Jalankan race/leak stress terarah; tambah tests untuk close idempotency dan reuse-after-release pada jalur kritis. |
| Inference/checkpoint/quantization compatibility | Load/save/state mismatch | inference 80.6%, training/checkpoint tests ada | Tambah round-trip compatibility/regression fixtures untuk format yang didukung. |

## Catatan

- Persentase coverage dipakai sebagai sinyal, bukan target utama. Prioritas adalah jalur numerik, error path, concurrency, dan boundary input tidak tepercaya.
- Item P1 checklist tetap tidak ditandai selesai sampai bukti audit/tes sesuai acceptance criteria tiap sub-item.