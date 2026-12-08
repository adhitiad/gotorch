# Executable `cmd/gguf`

> Status: `Implemented` · Path: `cmd/gguf/main.go`

## Ringkasan

CLI offline untuk runtime GGUF Go-native (TASK_14): memeriksa dan
memvalidasi file GGUF, me-load model GGUF dan melaporkan deskriptornya,
menghasilkan teks dari prompt, benchmark load + forward, mencetak manifest
kompatibilitas kuantisasi yang telah ditandatangani, dan menegosiasikan
kapabilitas operator ONNX terhadap registry CPU default. Semuanya berjalan
dalam GoTorch murni; tidak ada Python, CGo, atau runtime ONNX eksternal.

## Pemakaian

```bash
go run ./cmd/gguf help
go run ./cmd/gguf inspect --path=model.gguf
go run ./cmd/gguf validate --path=model.gguf
go run ./cmd/gguf load --path=model.gguf --dtype=F32
go run ./cmd/gguf generate --path=model.gguf --prompt="hello" --max-new=16
go run ./cmd/gguf benchmark --path=model.gguf --runs=5
go run ./cmd/gguf manifest
go run ./cmd/gguf capabilities --path=model.onnx
```

| Perintah | Flag wajib | Kegunaan |
| --- | --- | --- |
| `inspect` | `--path` | Mencetak versi, alignment, metadata, dan daftar tensor |
| `validate` | `--path` | Mem-parse file dan memverifikasi tensor dapat dibaca |
| `load` | `--path`, opsional `--dtype` (default `F32`) | Me-load model dan mencetak ringkasan deskriptor/manifest |
| `generate` | `--path`, `--prompt`, opsional `--max-new` | Menghasilkan teks; mengutamakan tokenizer dari metadata GGUF, fallback ke tokenizer demo kecil |
| `benchmark` | `--path`, opsional `--runs` (default 5) | Mengukur load + forward berulang pada input dummy tetap, dengan metrik heap/payload |
| `manifest` | opsional `--platform` (`GOOS/GOARCH`) | Mencetak manifest kompatibilitas kuantisasi sebagai JSON |
| `capabilities` | `--path` (file ONNX) | Menegosiasikan operator ONNX terhadap registry CPU default (JSON) |

## Kontrak

- Kesalahan argumen (flag hilang, perintah tak dikenal) keluar dengan kode
  `2`; kegagalan parse/load/generate keluar dengan kode `1`; sukses `0`.
- `generate` membatasi total token pada 128 atau posisi maksimum model,
  mana yang lebih kecil, sehingga generasi tidak melampaui konteks model.
- `benchmark` memakai input dummy tetap `[0 1 2 3]`; angka tokens/sec dan
  heap-nya bersifat komparatif, bukan klaim kualitas.

## Batasan

- Hanya arsitektur GGUF dalam subset inference yang didukung yang dapat
  di-load; arsitektur atau tipe tensor di luar subset gagal secara eksplisit
  saat load.
- `generate` tanpa tokenizer terikat GGUF memakai vocab BPE demo kecil
  (pad/bos/eos + `a`, `b`, `c`) agar prompt dapat didemonstrasikan; kualitas
  teks nyata memerlukan tokenizer terikat model.
- `capabilities` melaporkan subset registry operator CPU yang tertutup;
  backend rekomendasi yang hilang dilaporkan ke stderr, tidak disembunyikan.

## Lihat juga

- [Paket `inference`](inference.md)
- [Paket `interop`](interop.md)
- [Perkakas pengembang](../../README.md)
