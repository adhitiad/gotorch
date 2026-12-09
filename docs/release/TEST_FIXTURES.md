# Dokumentasi Test Fixture — T25.4.5

> **Status:** Inventarisasi per 9 Desember 2026 (T25.4.5). Berlaku untuk seluruh fixture yang dipakai test dan pipeline rilis.

## 1. Inventarisasi

Fixture test berada di direktori `testdata/` per paket. Benchmark input dipisahkan di tempat lain (§4) dan tidak pernah dibaca sebagai fixture test.

| Direktori | File | Fungsi |
|---|---|---|
| `src/data/testdata/` | `manifest.jsonl`, `tiny.png`, `tone.wav`, `frame-000.png`, `frame-001.png`, `frame-002.png` | Sampel kecil deterministik untuk loader/manifes data dan media |
| `src/distributed/testdata/` | 3 file biner kecil (nama adalah hash konten) | Fixture serialisasi/pesan distributed |
| `src/quantization/testdata/` | `double_quant_params_v1.bin` + 1 file hash | Parameter kuantisasi ganda |
| `src/ragged/testdata/` | 1 file hash | Struktur ragged |
| `src/registry/testdata/polyglot-python/` | `manifest.json`, `tokenizer.json` (226 byte, LF kanonik), `weights.safetensors` | Fixture interoperabilitas Python→Go; satu-satunya fixture dengan manifest digest lengkap (§2) |
| `src/sparse/testdata/` | 2 file hash | Matriks sparse |
| `src/tensor/testdata/` | 1 file hash | Serialisasi tensor |
| `src/training/testdata/` | `checkpoint_regression_v1.bin` + 1 file hash | Regresi format checkpoint v1 |

Total terinventarisasi per 9 Desember 2026: 20 file pada 8 direktori. Tidak ada test yang bergantung pada path lokal developer, direktori home, atau data eksternal jaringan: pencarian teks untuk rujukan path absolut (`C:\Users`, `/home/runner`, `USERPROFILE`) pada seluruh `*_test.go` kosong, dan seluruh fixture dibaca relatif terhadap direktori paket (`testdata/...`).

## 2. Integritas fixture

- **Polyglot Python fixture** adalah yang paling ketat: `manifest.json` mencatat digest SHA-256 dan ukuran setiap artefak, digest kosakata tokenizer, dan `min_runtime_version` yang harus sama dengan inti `gotorch.Version` berjalan — pada pohon development bentuknya `<core>-dev`, sehingga perbandingan memakai inti versinya (diuji di `src/registry/polyglot_fixture_test.go`). Timestamp di dalam manifest adalah tanggal tetap, bukan waktu dinding, sehingga regenerasi bersifat deterministik.
- **Byte-identical lintas platform** dijamin oleh `.gitattributes`: file JSON fixture polyglot dipaksa `eol=lf`, `weights.safetensors` ditandai `binary`, dan file Go/YAML/Markdown di seluruh repo dipaksa LF. Regresi CRLF pada fixture tokenizer ditutup oleh test khusus (T25.1): ukuran kanonik 226 byte dan digest cocok dengan manifest pada Windows maupun Linux.
- **Fixture golden biner lain** dijaga oleh asersi nilai eksak di test masing-masing (round-trip serialisasi dan nilai yang diketahui), bukan oleh file digest terpisah. Mengubah byte fixture mana pun tanpa mengubah ekspektasi test akan menggagalkan suite pada platform mana pun.

## 3. Membuat dan memperbarui fixture

Perubahan fixture tanpa alasan terdokumentasi dilarang: setiap perubahan harus menyebut alasan (kontrak format berubah, bug pada fixture lama, atau bump versi yang memang mengikat seperti `min_runtime_version`), disertai pembaruan ekspektasi test dalam commit yang sama.

Fixture polyglot diregenerasi hanya dengan exporter terpaku:

```bash
# Toolchain terpaku (tercatat di header export_artifact.py):
# CPython 3.14.5, PyTorch 2.12.0 (CPU), safetensors 0.7.0
python tools/polyglot-python-export/export_artifact.py --output src/registry/testdata/polyglot-python
go test ./src/registry/ ./src/polyglot/
git diff src/registry/testdata/polyglot-python   # tinjau: hanya field yang dimaksud yang berubah
```

Exporter menulis JSON dengan LF eksplisit dan kunci terurut, tensor dalam urutan terurut, dan tanpa nilai waktu dinding; optimizer state simulasi sengaja **tidak** diserialisasi dan hanya dilaporkan pada conversion report. Setelah regenerasi, tokenizer harus tetap 226 byte dan tidak boleh ada diff pada `weights.safetensors` kecuali nilai tensor memang berubah secara disengaja. Contoh nyata: bump rilis 0.2.6 mengubah persis satu baris (`min_runtime_version`) pada manifest.

Fixture golden biner lain tidak memiliki generator; perbaikannya adalah edit biner yang disengaja oleh pemilik paket, disertai: (1) alasan pada pesan commit, (2) ekspektasi test yang diperbarui pada commit yang sama, dan (3) suite paket yang hijau pada minimal satu platform sebelum push. File bernama hash konten tidak boleh diganti isinya sambil mempertahankan nama lama.

## 4. Pemisahan dari data benchmark

- Input benchmark berada di `tools/pytorch-benchmark/inputs/` (`go-reference-results.json`, `go-simd-results.json`) dan hasil laporannya di `tools/pytorch-benchmark/results.json` serta `performance-report.json`; baseline publik diringkas di `docs/public/guides/PERFORMANCE_BASELINES.md`.
- Tidak ada test fungsional yang membaca file-file benchmark tersebut, dan tidak ada benchmark yang membaca `testdata/` paket sebagai input kinerja. Mencampur keduanya akan merusak kedua jaminan: integritas test dan reproduktibilitas angka.
