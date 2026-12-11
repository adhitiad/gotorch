# Executable `cmd/sft`

> Status: `Implemented` · Path: `cmd/sft/main.go`

## Ringkasan

Supervised fine-tuning (SFT) model bahasa kausal end-to-end murni Go: memuat checkpoint Hugging Face SafeTensors lewat loader TASK_32 yang terqualifikasi, melatih dengan record instruksi JSONL yang dirender template chat berversi, menulis checkpoint pelatihan yang dapat di-resume, lalu memuat ulang model hasil SFT untuk evaluasi dan lanjutan greedy singkat. Collate dataset menghasilkan label sejajar posisi dengan ignore `-100`; loss kausal trainer melatih setiap label dari logit posisi sebelumnya.

## Pemakaian

```bash
go run ./cmd/sft \
  -checkpoint-dir /path/to/hf-snapshot \
  -tokenizer /path/to/tokenizer.json \
  -dataset data.jsonl \
  -out sft-checkpoint.bin \
  -epochs 2 -lr 0.01 \
  -tokenizer-revision <tokenizer-revision>
```

Flag wajib: `-checkpoint-dir` (direktori snapshot berisi `config.json` dan `model.safetensors`), `-tokenizer` (`tokenizer.json` ByteLevel), `-dataset` (JSONL per baris `instruction`/`input`/`output`), `-out` (path checkpoint pelatihan), `-tokenizer-revision` (identitas tokenizer eksplisit yang disimpan di checkpoint). Opsional: `-epochs`, `-lr`, `-seed`, `-batch-size`, `-accum-steps`, `-max-len`, `-template` (default `chatml/1`, `llama3/1` juga didukung), `-source-revision` (default nama dasar direktori checkpoint). Record dataset yang malformed atau melewati batas ditolak collate, bukan dipotong.

Baris keluaran: `model architecture=...`, satu `epoch N loss=...` per epoch, `checkpoint saved path=...`, `reloaded=true eval_loss=...`, dan `inference continuation="..."` dari decoding greedy prompt dataset pertama pada model hasil reload. Alur end-to-end dicakup `TestSFTCLIEndToEnd` di `cmd/sft`, yang membangkitkan fixture checkpoint Llama tied kecil di direktori temp (tanpa jaringan, tanpa Python).

## Kontrak

- Pemuatan ketat: bobot hilang/tidak kompatibel, kosakata, atau special token yang tidak cocok gagal sebelum model apa pun diterbitkan; identitas checkpoint pelatihan (revisi sumber, revisi tokenizer, versi template, arsitektur) harus cocok saat restore atau restore ditolak sebelum state hidup berubah.
- Training memakai jalur forward/backward eager saja (target float32). Head/embedding packed forward-only ditolak.
- Checkpoint pelatihan memulihkan model, optimizer (termasuk learning rate), scheduler, sampler, RNG recipe, dan progres. Gradien tape dan kelompok akumulasi terbuka tidak dipulihkan; checkpoint diambil hanya di antara panggilan `Train` pada batas optimizer-step.
- Model hasil reload adalah load baru ditambah `Restore`; evaluasi dan inference greedy berjalan pada bobot hasil restore tersebut.

## Batasan

- Hanya float32; tidak ada klaim mixed precision, backward terkompilasi, atau training terdistribusi.
- Node graf tape terakumulasi sampai tape ditutup (sekitar 151 node/step pada fixture kualifikasi kecil); run yang sangat panjang membutuhkan pekerjaan pruning autograd mendatang.
- `-dataset` mematerialkan sampai 1 juta record di memori (dibatasi kontrak source-dataset data engine).
- Penurunan loss pada fixture kecil membuktikan kapasitas memorisasi jalurnya, bukan kualitas model secara umum.

## Lihat juga

- [Paket `training`](training.md)
- [Paket `optim`](optim.md)
- [Contoh `cmd/dpo`](cmd-dpo.md)
