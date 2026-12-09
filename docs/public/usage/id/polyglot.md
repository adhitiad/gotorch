# Paket polyglot

> Status: `Experimental` · Import: `github.com/adhitiad/gotorch/src/polyglot` · Bahasa: Indonesia

## Ringkasan

Matriks tanggung jawab bahasa berversi dan kebijakan negosiasi adapter
gagal-tertutup untuk tooling Python eksternal dan adapter compute Rust
opsional. Hanya kontrak murni: tanpa eksekusi proses, tanpa transport,
tanpa protokol payload.

## Penggunaan

```bash
go doc github.com/adhitiad/gotorch/src/polyglot
go test ./src/polyglot -count=1
```

## Kontrak

- `Responsibilities()` mengembalikan matriks terbitan (`ContractVersion = 1`):
  Go memiliki semantik tensor, loading model, inferensi, memori,
  penjadwalan, kontrol terdistribusi, dan orkestrasi; Python paling tinggi
  `optional` sebagai tooling eksternal dan `unsupported` pada semua jalur
  runtime; Rust hanya `experimental` untuk peran compute/protokol host
  yang terbatas dan tidak pernah `required`.
- Level integrasi (`required`, `optional`, `experimental`, `unsupported`)
  menyatakan ketergantungan, bukan kematangan. Matriks divalidasi sebagai
  himpunan tertutup: area duplikat, pernyataan tidak ter-trim, peran
  Python/Rust `required`, atau peran Go `unsupported` ditolak.
- `Negotiate` menilai satu `Advertisement` tak tepercaya terhadap
  `HostRequirements` tepercaya. Advertisement tidak valid, bahasa `go`,
  versi protokol tak cocok, operasi hilang, dan operasi eksperimental
  yang tidak diizinkan menghasilkan hasil incompatible dengan kode alasan
  tertutup — tidak pernah diterima diam-diam. Kebutuhan host yang tidak
  valid adalah error.
- Setiap hasil membawa fallback eksplisit (`pure_go` atau `fail_closed`).
- `Discover` menilai `AdvertisementSource` yang berbatas: hasil
  per-adapter independen terurut berdasarkan ID adapter, duplikat
  incompatible sesudah kemunculan pertama, dan tidak ada hasil parsial
  bila batas sumber terlampaui.
- Paket ini leaf (hanya `src/errs` plus pustaka standar), jadi
  mengimpornya tidak pernah membutuhkan Python, Rust, CGo, atau layanan
  jaringan.

## Verifikasi

```bash
go test ./src/polyglot -count=1
```

## Lihat juga

- [Panduan interoperabilitas polyglot](../../guides/POLYGLOT_INTEROPERABILITY.md) · [Paket `interop`](interop.md) · [Paket `compute`](compute.md)
