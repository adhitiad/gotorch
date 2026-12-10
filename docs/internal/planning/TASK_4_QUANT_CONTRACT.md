# TASK_4 Quantization Contract (T4.9.1/T4.9.2)

## Affine metadata (tersedia di `src/quantization/quant.go`)
- `QuantParams`: `Scheme`/granularitas (`per_tensor|per_channel|per_block|none`), `Scales`, `ZeroPoints`, `Axis`, `BlockSize`, `Signedness` (`signed|unsigned`), `Rounding` (`nearest|stochastic|floor|ceil`).
- Mapping affine: `q = round(x / scale + zero_point)` (lihat `ScaleZeroPoint`/komentar kontrak).
- Validasi: skala positif, panjang scales/zero_points konsisten, axis/block size valid, signedness/rounding/scheme valid.

## Verifikasi perilaku saat ini (evidence)
- `go test ./src/quantization -run "TestQuantParams|TestScaleZeroPoint|TestScheme|TestRounding" -count=1` PASS.
- `go test ./src/quantization -run "TestInt8|TestInt4|TestNF4|TestFP4|TestQuant" -count=1` PASS.

## Batas
- `Signedness` adalah metadata kontrak; enforcement per-format kernel/codec perlu diaudit per format saat format baru/unsigned path ditambah.
- Kontrak publik terpisah belum dipublikasikan sebagai dokumen API khusus; update dokumen publik hanya saat perilaku/kontrak yang didukung berubah dan tervalidasi.
