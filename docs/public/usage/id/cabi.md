# Paket cabi

> Status: `Experimental` · Import: `github.com/adhitiad/gotorch/src/cabi` · Bahasa: Indonesia

## Ringkasan

Inti murni-Go dari ekspor FFI flat C ABI GoTorch yang opt-in (ADR-0024;
surface v2 menurut ADR-0025): tabel handle opaque ber-mutex untuk tensor,
graph, dan value graph; kode error plus penyimpan error terakhir; siklus
hidup tensor float32 dan float64; operasi elementwise broadcasting dan matmul
rank-2 pada backend referensi Pure Go; serta konstruksi/eksekusi graph dengan
cache kompilasi per graph. Paket ini sendiri zero-CGO — shim cgo
(`cmd/gotorch-cabi`, build tag `gotorch_cabi`) adalah target build opt-in
terpisah.

## Penggunaan

```bash
go doc github.com/adhitiad/gotorch/src/cabi
go test ./src/cabi -count=1
# Shared library dibangun terpisah (butuh toolchain C):
go build -tags gotorch_cabi -buildmode=c-shared -o gotorch_cabi ./cmd/gotorch-cabi
```

## Kontrak

- Handle adalah `uint64` opaque; `0` berarti null/gagal. Setiap handle
  bukan-nol dimiliki pemanggil dan wajib dibebaskan tepat sekali via
  `TensorFree` (tensor dan graph); handle value graph ikut musnah bersama
  graph-nya dan menolak free langsung. Double-free/use-after-free
  mengembalikan `GT_ERR_INVALID_HANDLE` tanpa crash.
- Semua data buffer disalin melintasi batas ABI (tanpa aliasing, tanpa
  memori bersama). Graph execute meminjam tensor input selama panggilan
  sinkron dan menutup tensor intermediate produksi secara internal setelah
  ekstraksi output.
- Kode error adalah `GT_OK`/`GT_ERR_*` negatif (termasuk
  `GT_ERR_DTYPE_MISMATCH`); `SetLastError`/`RecordPanic`/`LastErrorSnapshot`
  menjadi dasar containment panic shim — panic Go tidak pernah melintasi ABI.
- Input C yang tidak tepercaya divalidasi batasnya sebelum alokasi: jumlah
  elemen (`MaxTensorElements` = 2^28), rank shape (`MaxShapeRank` = 32),
  jumlah node/value graph (`MaxGraphNodes`/`MaxGraphValues`), dan panjang
  nama graph (`MaxGraphNameBytes` = 1024).
- Operasi berjalan pada backend referensi Pure Go: portable, deterministik,
  dan aman konkuren; v2 hanya mendukung float32/float64.
- Execute graph mengompilasi sekali per handle graph (plan + executor +
  registry di-cache); setiap mutasi membatalkan cache; eksekusi pada satu
  graph diserialisasi internal, sedangkan graph berbeda dapat berjalan
  bersamaan.
- Graf build default (`go build ./...`, `CGO_ENABLED=0`) menyertakan paket
  ini tanpa perubahan — toolchain C hanya dibutuhkan untuk shim ber-tag.

## Batasan

- Hanya surface v2: tanpa dtype float16/bfloat16/integer, tanpa broadcast
  matmul, tanpa konstanta/atribut node graph, kompilasi graph pada
  `MaxWorkers=1` tanpa slot reuse, tanpa cancellation/timeout, dan tanpa
  kernel GPU.

## Verifikasi

```bash
go test ./src/cabi -count=1
CGO_ENABLED=0 go build ./...
```

## Lihat juga

- [Panduan interoperabilitas polyglot](../../guides/POLYGLOT_INTEROPERABILITY.md) · [Executable `cmd/gotorch-cabi`](cmd-gotorch-cabi.md) · [Paket `compute`](compute.md) · [Paket `compiler`](compiler.md)