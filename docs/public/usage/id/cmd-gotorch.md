# Executable `cmd/gotorch`

> Status: `Implemented` · Path: `cmd/gotorch/main.go`

## Ringkasan

CLI untuk utilitas data dan inspeksi runtime GoTorch. Perintah: `version`, `help`, `tokenize`, `env`, `model`, `validate`, `dispatch`, `registry`, `profile`.

## Pemakaian

```bash
go run ./cmd/gotorch version
go run ./cmd/gotorch tokenize --tokenizer=byte --text="halo dunia"
go run ./cmd/gotorch tokenize --tokenizer=bpe --text="hello world" --vocab=200
go run ./cmd/gotorch tokenize --tokenizer=wordpiece --text="hello world" --vocab=200
go run ./cmd/gotorch tokenize --tokenizer=unigram --text="hello world" --vocab=200
go run ./cmd/gotorch env
go run ./cmd/gotorch dispatch --op=add --dtype=float32 --layout=contiguous
go run ./cmd/gotorch help
```

## Flag `tokenize`

- `--tokenizer`: `byte` (default), `bpe`, `wordpiece`, `unigram`.
- `--text`: wajib; teks yang akan di-encode lalu di-decode kembali.
- `--vocab`: ukuran kosakata untuk tokenizer yang dilatih dari teks; default `200`.

Perintah mencetak tokenizer, teks asli, ukuran vocabulary, jumlah token, IDs, token, dan hasil decode.

## Flag `dispatch`

- `--op`: wajib; nama operasi dipisah koma, maksimal 16 nama berbeda.
- `--dtype`: nama dtype GoTorch; default `float32`.
- `--layout`: `contiguous` (default) atau `strided`.
- `--preference`: opsional, jenis backend `reference`, `simd`, atau `blas`.

Perintah melaporkan coverage backend yang dideklarasikan dan kode `problems` terstruktur untuk operasi, dtype, layout, dan backend yang tidak didukung. Perintah tidak mengeksekusi kernel dan tidak mengalokasikan payload tensor.

## Kontrak

- Karena tokenizer BPE/WordPiece/Unigram dilatih dari argumen `--text`, hasilnya deterministik untuk input yang sama.
- `byte` tidak perlu training dan memakai vocabulary 256 byte.
- `--vocab` terlalu kecil untuk teks tertentu dapat menghasilkan vocabulary yang lebih kecil dari nilai yang diminta.
- Kesalahan argumen menghasilkan exit code `2`; kesalahan encode/decode menghasilkan exit code `1`.
- Semua perintah memakai envelope JSON/text stabil dari kontrak CLI.

## Batasan

- Perintah `convert`, `benchmark`, dan `serve` terpadu belum menjadi bagian executable ini; serving tetap berada di batas komposisi app `app/serving`.
- Grup perintah CLI masih berkembang; penambahan perintah mengikuti kontrak CLI yang dipublikasikan.

## Lihat juga

- [Paket `data`](data.md)
- [Paket root](root.md)
- [Panduan pengembang](../../README.md)
