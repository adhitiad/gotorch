# TASK_4 — Katalog Prioritas Operasi Dense (T4.3.2)

Dokumen ini adalah bukti audit/prioritas untuk T4.3.2. Ini bukan roadmap baru.

## Status bukti

- **Declared compute reference (CPU, float32/float64, contiguous output; strided input diterima):** `add, sub, mul, div, neg, exp, log, relu, abs, sqrt, sigmoid, tanh, gt, lt, eq, max, min, sum, mean, sum_axes, mean_axes, matmul`.
- **Coverage matrix:** `src/compute/coverage.go` (`DefaultCPUCoverage`).
- **Autograd built-in (sebagian):** `add, sub, mul, div, neg, exp, log, sum, mean, matmul` (`src/autograd/ops.go`).

## Keputusan kontrak (T4.3.2)

- **Comparison output bool:** belum didukung oleh kontrak compute reference saat ini karena kernel compute float32/float64 menulis output dtype yang sama. `gt/lt/eq` saat ini mengembalikan **mask float 0/1** (`float32/float64`). Kontrak bool-mask dapat ditambahkan saat output dtype bool didukung end-to-end oleh compute/tensor/autograd/registry.
- **Domain div/log (harmonized T4.3.4 progres):** compute reference dan autograd mengikuti IEEE-754 untuk float32/float64 (`div` by zero -> Inf/NaN; `log(0)` -> -Inf; `log(negatif)` -> NaN). Tes autograd/compute diperbarui. Kontrak final tetap harus didokumentasikan di API/dtype matrix.

## Katalog prioritas

| Kelas | Op prioritas | Status compute ref | Status autograd | Catatan |
|---|---|---:|---:|---|
| Binary aritmatika | add, sub, mul, div | Declared | Declared | Broadcast binary didukung compute ref; autograd punya broadcast/reduction. |
| Unary matematika | neg, abs, exp, log, sqrt | Declared (abs/sqrt baru) | neg/exp/log declared | abs/sqrt belum ada autograd built-in. |
| Aktivasi | relu, sigmoid, tanh | Declared | relu/log/exp primitives ada; sigmoid/tanh autograd belum dedicated | Kandidat NN/ML umum. |
| Comparison | gt, lt, eq, ne, ge, le | gt/lt/eq declared (mask float 0/1) | Belum declared | ne/ge/le belum; keputusan bool-mask terbuka. |
| Reduction | sum, mean, sum_axes, mean_axes, max/min reduction | sum/mean/sum_axes/mean_axes declared; max/min reduction belum | sum/mean/axis declared | Perlu var/std/argmax/argmin sesuai kebutuhan. |
| Shape/indexing | reshape/view/transpose/slice, concat, stack, split, gather, scatter, where/mask | `concat,stack,split,where,gather,scatter` declared di compute ref (float32/float64 contiguous; axis via `Axes[0]`; where mask float 0/1; gather/scatter index int32/int64) | transpose/permute/reshape/slice ada di tensor/autograd paths terpisah | Integrasi autograd/registry/NN dan varian mask lanjutan masih terbuka. |
| Linalg/dense | matmul, batched matmul, dot/outer/norm | matmul declared; dot/outer/norm ada di `src/linalg` | matmul declared | Batched matmul/broadcast semantik perlu T4.4.2. |

## Acceptance gap (per op declared compute)

Tes acceptance harus mencakup: positive, negative, empty (jika relevan), overflow/domain, layout/strided, dtype (float32/float64; unsupported dtype ditolak). `src/compute/t4_3_acceptance_test.go` ditambahkan sebagai bukti tabel untuk op declared saat ini; gap yang belum tertutup harus tetap tercatat di checklist.