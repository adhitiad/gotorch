# Panduan penggunaan GoTorch — Bahasa Indonesia

Dokumentasi ini menjelaskan cara memakai **seluruh** codebase GoTorch: 24 paket di `src/`, facade root, dan 5 executable di `cmd/`. Setiap topik memiliki satu halaman. Status diambil dari [`docs/TASK.md`](../../TASK.md), bukan dari keberadaan file atau interface saja.

## Status

- `Implemented`: task terkait sudah `[x]` di `docs/TASK.md` dan contoh pada halaman memakai API yang benar-benar tersedia.
- `Parsial`: sebagian API tersedia, sebagian lagi masih direncanakan.
- `Planned`: belum ada implementasi; contoh diberi label **hipotetis / tidak dapat dikompilasi**.
- `di luar task kanonik P0–P13`: paket ada dan terimplementasi, tetapi tidak memiliki task ID P0–P13.

Sebelum 1.0, API dapat berubah. Lihat [review API P0](../../P0_API_REVIEW.md).

## Facade root

| Topik | Status | Import |
| --- | --- | --- |
| [`gotorch`](root.md) | Implemented | `github.com/adhitiad/gotorch` |

## Paket `src/`

| Topik | Status | Fase |
| --- | --- | --- |
| [`autograd`](autograd.md) | Implemented | P2 |
| [`compiler`](compiler.md) | Implemented | P7 |
| [`compute`](compute.md) | Implemented | P3 |
| [`data`](data.md) | Implemented | P6 |
| [`device`](device.md) | Implemented (di luar task kanonik P0–P13) | — |
| [`distributed`](distributed.md) | Implemented | P0 + P10 |
| [`dtype`](dtype.md) | Implemented | P0 |
| [`errs`](errs.md) | Implemented | P0 |
| [`generation`](generation.md) | Implemented | P8 |
| [`inference`](inference.md) | Implemented | P8 |
| [`interop`](interop.md) | Parsial | P11 |
| [`memory`](memory.md) | Implemented | P4 |
| [`nn`](nn.md) | Implemented | P5 |
| [`optim`](optim.md) | Implemented | P5 |
| [`peft`](peft.md) | Implemented | P5 |
| [`platform`](platform.md) | Implemented | P0 |
| [`quantization`](quantization.md) | Implemented | P9 |
| [`runtime`](runtime.md) | Implemented | P0 |
| [`scheduler`](scheduler.md) | Implemented | P4 |
| [`shape`](shape.md) | Implemented | P0/P1 |
| [`storage`](storage.md) | Implemented | P0/P1 |
| [`tensor`](tensor.md) | Implemented | P1 |
| [`training`](training.md) | Implemented | P8 |
| [`transformer`](transformer.md) | Implemented | P5 |

## Executable `cmd/`

| Topik | Status | Perintah |
| --- | --- | --- |
| [`gotorch`](cmd-gotorch.md) | Implemented | `go run ./cmd/gotorch` |
| [`inference`](cmd-inference.md) | Implemented | `go run ./cmd/inference` |
| [`sft`](cmd-sft.md) | Implemented | `go run ./cmd/sft` |
| [`lora`](cmd-lora.md) | Implemented | `go run ./cmd/lora` |
| [`dpo`](cmd-dpo.md) | Implemented | `go run ./cmd/dpo` |

## Bahasa

- [Bahasa Indonesia](README.md) (Saat ini)
- [English](../en/README.md)
- [日本語](../jp/README.md)
- [中文](../zh/README.md)

## Catatan

Dokumentasi ini tidak menambah atau mengubah API. Contoh untuk modul yang belum selesai diberi label jelas dan tidak boleh dianggap sebagai kontrak yang sudah berlaku. Kontrak kanonik tetap berada di `docs/TASK.md`, `docs/CORE_CONTRACTS.md`, dan dokumentasi fase terkait.

GPU, TPU, dan NPU **belum didukung untuk eksekusi**. `device.Deteksi()` hanya dapat melaporkan informasi GPU secara pasif. Dukungan akselerator baru merupakan rencana masa depan dan belum direpresentasikan sebagai task P0–P13 di `docs/TASK.md`.
