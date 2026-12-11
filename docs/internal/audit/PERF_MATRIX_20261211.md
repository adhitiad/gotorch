# Generator Allocation-Churn Fix and Cross-Framework Benchmark Matrix (2026-12-11)

> **Status:** Selesai sebagai pengukuran satu-host interim. Klasifikasi:
> TASK.md P24-008 (benchmark komparatif lintas platform — **tetap terbuka**,
> matriks ini satu host Windows dan TensorFlow tidak terukur) dengan
> kebijakan pengukuran TASK_28. Perbaikan churn dicatat di off-task
> `OFF-20261211-008`. Tidak ada klaim "GoTorch lebih cepat dari X" secara
> menyeluruh; verdict diberikan per-workload dengan angka.

## 1. Perbaikan churn alokasi generator

### Akar masalah (terprofil, bukan tebakan)

Profil alokasi (`-memprofile` pada `TestGGUFRealQ6KPerfEvidence` packed,
sebelum fix): total tersampel 69,5 GB; dua situs teratas adalah
`tensor.readLogicalBytesLocked` (28,9 GB flat) dan
`tensor.decodeElements[float32]` (25,1 GB flat), dengan
`transformer.sliceBufferRange` kumulatif 70% — ia membaca **seluruh**
tabel RoPE (32768 posisi) hanya untuk mengambil satu baris per layer
per token. Hipotesis awal (salinan leaf per langkah) terbukti hanya
sebagian: setelah borrowed leaves, churn per-request tidak berubah;
setelah `sliceBufferRange` diperbaiki, turun 85%.

### Fix yang diterapkan

1. **Borrowed leaves untuk inferensi** (`autograd.Tape.NewVariableBorrowed`
   + `nn.NewContextWithBorrowedLeaves`, dipakai `ggufLoadedModel.Forward`
   dan `forwardWithKVState`): leaf parameter menahan (retain) handle
   alih-alih deep-copy per langkah. Semantik training tidak berubah
   (context default tetap menyalin). Kontrak: parameter wajib stabil
   selama forward inferensi.
2. **`sliceBufferRange` membaca rentang saja** lewat view
   `Tensor.Narrow` alih-alih `tensor.Read` atas seluruh buffer RoPE.
3. **`PackedLinear.Forward`** mengalokasikan `outValues` dengan
   kapasitas penuh di awal (menghapus pertumbuhan append berulang).

### Hasil terukur (metode identik, checkpoint sama)

| Ukuran | Sebelum fix | Sesudah fix |
| --- | ---: | ---: |
| Decode inter-token (packed, median callback) | 527 ms/token (1,90 tok/s) | **263 ms/token (3,81 tok/s)** |
| TTFT median packed | 1.537 ms | 1.099 ms |
| Total request 8 token (median) | 5.270 ms | 2.939 ms |
| Alokasi per token (uji memori T36.3, request pertama) | 971,5 MB/token | **145,7 MB/token (−85%)** |
| Total alokasi tersampel profil perf penuh | 69,5 GB | 19,9 GB (−71%) |
| Token hasil | (acuan) | identik, kualitas 4/4 prompt tetap |

Sisa churn teratas sesudah fix (profil kedua): `HeapAllocator.Allocate`
4,4 GB (alokasi storage aktivasi per op — desain tape per-op saat ini),
`readLogicalBytesLocked` kumulatif 6,6 GB (jalur `nn.readValues` generik),
dan `skeletonStorageFor` 1,8 GB (beban muat lazy, bukan decode). Rasio
perbaikan dense tidak diukur ulang (run dense penuh butuh ~26 menit
sebelum fix); angka dense T36.4 tetap berlaku sebagai baseline lama.

## 2. Matriks benchmark lintas framework

### Metode

- Host: Windows AMD64, Ryzen 5 5600G (12 logis), RAM 15,3 GB, Go 1.27.4,
  Python 3.14.5 (`py`), Rust 1.100.1.
- Go: `GOAMD64=v1 CGO_ENABLED=0`, `GOMAXPROCS=12`, benchmark eksisting
  repo (`BenchmarkCPUElementwise`, `BenchmarkCPUMatMulReference`,
  `BenchmarkCPUModelLevel`), 200 ms × 5, median dilaporkan.
- PyTorch 2.12.0+cpu (sudah terpasang, tanpa instalasi apa pun):
  skrip sekali pakai di luar repo, warmup 20, timing loop penuh dibagi
  repetisi, thread 12 dan 1 dilaporkan terpisah.
- Candle: proyek cargo sekali pakai di luar repo, `candle-core` 0.11.1,
  device CPU, build release (1m34s). Dependensi lolos guard Foster
  (`pastey` ditandai look-alike exit 10 dan **disetujui eksplisit pemilik**
  sesudah rantai `tokenizers ← candle-core` diverifikasi).
- Burn: proyek cargo sekali pakai, `burn` 0.22.1 gagal API (jalur
  `burn::backend::ndarray` hilang + generik `Tensor` berubah) → di-pin
  `burn` 0.19 (guard Foster bersih untuk penambahan, lalu flag
  `adler2`/`pastey` exit 10 **disetujui eksplisit pemilik**), backend
  NdArray CPU, build release.
- TensorFlow: **tidak diukur** — paket tidak terpasang di host dan
  instalasinya (~600 MB) sengaja tidak dilakukan sesi ini.
- Output framework lain tidak diverifikasi numerik silang (skrip Candle/Burn
  hanya timing; PyTorch memeriksa dirinya sendiri). Bentuk/dtype sama,
  tetapi ini batas bukti matriks ini.

### Hasil (median ns/op; lebih kecil lebih cepat)

| Workload | GoTorch (Pure Go ref) | PyTorch 12T | PyTorch 1T | Candle 0.11.1 CPU | Burn 0.19 NdArray |
| --- | ---: | ---: | ---: | ---: | ---: |
| Elementwise add f32 n=65536 | 907.250 | 14.414 | **11.424** | 54.381 | 112.005 |
| Matmul f32 64×64 | 227.250 | 8.550 | 8.567 | **7.325** | 22.764 |
| MLP kecil batch=1 (64→64→10) | 58.424* | 38.751 | 27.853 | **4.792** | 29.956 |

\* Bench Go `mlp-small/mixed` memakai parameter dtype campuran, bukan
f32 murni seperti tiga framework lain — perbandingan MLP karenanya
mendekati, bukan identik. Go juga tidak menjalankan GOEXPERIMENT=simd
pada run ini (backend `purego-reference`).

### Verdict per workload (ambang materialitas TASK_28: ≥10%, CV ≤20%)

- **Elementwise:** PyTorch tercepat. GoTorch **tidak menang** (63–79×
  lebih lambat dari PyTorch; 17× dari Candle).
- **Matmul 64×64:** Candle tercepat, PyTorch rapat. GoTorch **tidak
  menang** (~27–31×).
- **MLP kecil:** Candle tercepat jauh. GoTorch **tidak menang**
  (terlambat ~2× dari PyTorch 1-thread bahkan dengan caveat dtype campuran).
- **Inferensi GGUF packed (konteks, bukan matriks framework umum):**
  GoTorch packed sesudah fix 263 ms/token pada Qwen2.5-0.5B Q6_K vs
  llama.cpp/Ollama ~20 ms/token pada file yang sama — GoTorch masih
  ~13× lebih lambat dari llama.cpp untuk decode, meski kernel packed
  terisolasi sehat. PyTorch/Candle/Burn tidak menjalankan workload
  GGUF packed ini sehingga tidak ada baris perbandingannya.

**Kesimpulan yang diizinkan bukti:** tidak ada workload umum pada
matriks ini di mana GoTorch menang atas framework pembanding. Kemenangan
yang terukur dan dapat diklaim tetap internal dan sempit — jalur packed
vs dense GoTorch sendiri (T36.4: load 2,6 dtk vs 118 dtk; decode, token
identik) — ditambah potensi cold-start/footprint yang **belum diukur**
pada sesi ini dan tidak dinyatakan sebagai hasil.

## 3. Reproduksi

```bash
# Go (pengaturan kolektor TASK_28)
GOAMD64=v1 CGO_ENABLED=0 go test ./src/compute -run=NONE -bench "BenchmarkCPUElementwise$|BenchmarkCPUMatMulReference|BenchmarkCPUModelLevel" -benchtime=200ms -count=5 -benchmem
# PyTorch (skrip sekali pakai: tiga workload di atas, warmup 20, median dari loop penuh)
py torch_bench.py 12   # dan: py torch_bench.py 1
# Candle / Burn: proyek cargo sekali pakai di luar repo (cargo new; foster-oss guard;
# cargo add candle-core / burn@0.19; cargo build --release; jalankan binernya)
```

Churn fix diverifikasi dengan perintah T36.3/T36.4 yang sudah ada
(`TestGGUFRealQ6KMemoryMeasurement`, `TestGGUFRealQ6KPerfEvidence` mode packed).
Native CI tidak dijalankan sesi ini (tidak ada commit/push).
