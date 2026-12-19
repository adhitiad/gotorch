# Executable `cmd/gotorch-cabi`

> Status: `Experimental` · Path: `cmd/gotorch-cabi/main.go`

## Ringkasan

Target shared library flat C ABI GoTorch yang opt-in (ADR-0024; v2 menurut
ADR-0025). Ini artefak build, bukan CLI: pembangunannya menghasilkan
`gotorch_cabi.dll`/`.so` plus header C yang dihasilkan untuk konsumen FFI
(C, C++, Python ctypes/cffi, C# P/Invoke, Rust). Seluruh logika ada di paket
`cabi` murni-Go; command ini adalah shim cgo `//export` tipis dengan
containment panic dan konversi terbatas input C tak tepercaya di setiap
batas. Tanpa build tag, command ini dikompilasi sebagai stub no-op sehingga
`go build ./...` tidak pernah membutuhkan toolchain C.

## Pemakaian

```bash
# Butuh CGo + toolchain C (gcc/clang/zig cc); core tetap zero-CGO.
go build -tags gotorch_cabi -buildmode=c-shared -o gotorch_cabi ./cmd/gotorch-cabi
# Kontrak konsumen stabil: src/cabi/gotorch.h (versi ABI 20000)
# Kualifikasi Linux: job CI cabi-export (AMD64 + ARM64)
```

## Kontrak

- Surface v2: siklus hidup tensor (f32/f64), operasi elementwise
  broadcasting, matmul rank-2, konstruksi + eksekusi graph dengan cache
  kompilasi per graph, dan himpunan kode op `GT_OP_*` tertutup.
- Setiap ekspor mengembalikan `GT_OK`/kode negatif, atau handle `0` pada
  gagal; panic menjadi `GT_ERR_PANIC` dan tidak pernah melintasi ABI; input
  C divalidasi batasnya sebelum alokasi.
- Tanpa tag, command dikompilasi sebagai stub no-op — graf build default
  tetap zero-CGO.

## Batasan

- Tidak dapat dijalankan sebagai CLI (`main` no-op); command ini ada untuk
  di-link.
- Hanya float32/float64; tanpa konstanta/atribut graph; tanpa cancellation.
- Dukungan Linux baru dikualifikasi setelah first green run job CI
  `cabi-export` (belum diklaim pada saat penulisan).

## Lihat juga

- [Paket `cabi`](cabi.md)
- [Panduan interoperabilitas polyglot](../../guides/POLYGLOT_INTEROPERABILITY.md)
- [ADR-0024](../../adr/0024-opt-in-flat-c-abi-export.md) · [ADR-0025](../../adr/0025-c-abi-v2-dtype-broadcast-graph.md)