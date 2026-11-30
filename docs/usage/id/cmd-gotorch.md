# Executable `cmd/gotorch`

> Status: `Implemented` · Path: `cmd/gotorch/main.go` · Fase: P6 (data engine)

## Ringkasan

CLI kecil untuk mencoba tokenizer dan menampilkan ringkasan paket `data`. Perintah yang tersedia: `version`, `tokenize`, `help`.

## Pemakaian

```bash
go run ./cmd/gotorch version
go run ./cmd/gotorch tokenize --tokenizer=byte --text="halo dunia"
go run ./cmd/gotorch tokenize --tokenizer=bpe --text="hello world" --vocab=200
go run ./cmd/gotorch tokenize --tokenizer=wordpiece --text="hello world" --vocab=200
go run ./cmd/gotorch tokenize --tokenizer=unigram --text="hello world" --vocab=200
go run ./cmd/gotorch help
```

## Flag `tokenize`

- `--tokenizer`: `byte` (default), `bpe`, `wordpiece`, `unigram`.
- `--text`: wajib; teks yang akan di-encode lalu di-decode kembali.
- `--vocab`: ukuran kosakata untuk tokenizer yang dilatih dari teks; default `200`.

Perintah mencetak tokenizer, teks asli, ukuran vocabulary, jumlah token, IDs, token, dan hasil decode.

## Kontrak

- Karena tokenizer BPE/WordPiece/Unigram dilatih dari argumen `--text`, hasilnya deterministik untuk input yang sama.
- `byte` tidak perlu training dan memakai vocabulary 256 byte.
- `--vocab` terlalu kecil untuk teks tertentu dapat menghasilkan vocabulary yang lebih kecil dari nilai yang diminta.
- Kesalahan argumen menghasilkan exit code `2`; kesalahan encode/decode menghasilkan exit code `1`.

## Batasan

- Ini adalah CLI demo, bukan CLI produksi; belum ada output JSON, subcommand model, atau opsi file.
- Tidak memuat dataset dari disk dan tidak memakai `src/inference`.
- Belum ada task P12 yang menetapkan grup perintah CLI stabil; antarmuka ini dapat berubah.

## Lihat juga

- [Paket `data`](data.md)
- [Paket root](root.md)
- [Daftar task P12](../../TASK.md#p12--ecosystem--tooling)
