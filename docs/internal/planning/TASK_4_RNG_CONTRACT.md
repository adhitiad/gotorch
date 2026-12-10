# TASK_4 RNG Contract (T4.7)

## Ownership
- RNG state dimiliki per komponen/per run. Setiap komponen membuat instance `rng.Generator` sendiri (`rng.New(seed)` atau `rng.FromState(...)`).
- Tidak ada state RNG global mutable di package `src/rng`.
- `Generator` **tidak aman** untuk akses konkuren tanpa sinkronisasi eksternal; pemakaian konkuren harus memakai instance terpisah per worker/goroutine atau mutex milik pemanggil.

## Primitives (tersedia di `src/rng`)
- Deterministik berbasis seed: `Uint64`, `Float64` (uniform [0,1)), `NormFloat64`.
- Sampling/init: `Uniform(min,max)`, `Normal(mean,stddev)`, `Bernoulli(p)`, `IntN(n)`, `Perm(n)`, `Shuffle([]int)`.

## State/Checkpoint
- State terserialisasi: `State{Seed, DrawCount}` (`MarshalBinary`/`UnmarshalState`, 16 byte little-endian).
- Restore: `FromState` merekonstruksi generator lalu fast-forward sejumlah `DrawCount` draw `Uint64`.
- Semantik ini kompatibel dengan pola checkpoint training yang menyimpan seed + draw count.

## Reproducibility
- **Target:** deterministik bitwise untuk seed + urutan pemanggilan primitive yang sama pada implementasi/toolchain Go yang sama.
- **Batas:** tidak diklaim bitwise-identik lintas versi Go/toolchain/runtime jika implementasi sumber RNG upstream berubah; untuk kebutuhan lintas-versi butuh fixture referensi/generator algoritma tetap.
- **Distribusi:** uji sanity statistik (mean/variance/rasio Bernoulli) ada, bukan bukti formal kualitas kriptografis.

## Evidence
- `src/rng/rng.go`, `src/rng/rng_test.go`
- `go test ./src/rng` PASS.
