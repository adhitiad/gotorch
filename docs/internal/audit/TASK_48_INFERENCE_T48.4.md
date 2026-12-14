# TASK 48 — Inference Step Overhead T48.4

> **Status:** T48.4 implemented and locally verified 2026-12-14 (bukan
> clean-tree rerun; T48.5 owns final clean evidence and the
> Pass/Partial/Blocked decision vs PyTorch). Host sesi ini terkontensi
> berat (CPU total 100% pada semua core oleh proses lain), sehingga
> angka wall-clock sesi ini **tidak** diklaim sebagai klaim performa;
> bukti before/after memakai process CPU time dan proporsi profil
> dalam sesi yang sama.

## Profil satu KV decode step (sebelum perubahan)

`go test -cpuprofile` atas `TestSmolLM2PinnedIncrementalTimingT44`
terpin, GOMAXPROCS=1, CGO_ENABLED=0 (sesi profil 169,8 dtk termasuk
load dan gerbang paritas):

| Fungsi | Cum | Catatan |
|---|---:|---|
| `transformer.DecoderOnlyModel.ForwardWithKV` | 87,14 dtk (52,7%) | total jalur inkremental dalam sesi |
| `nn.(*Linear).Forward` | 68,14 dtk (41,2%) | 78% dari ForwardWithKV |
| `nn.linearData` (+ `transpose2D`, `readValues`, `matMulData`) | 40,30 dtk | konversi float64 + transpose bobot per panggilan |
| `tensor.CopyWithAllocator` di bawah Linear | ~21,7 dtk | salinan parameter per langkah (context baru) |
| `transformer.(*TokenEmbedding).Forward` | 9,71 dtk | salinan tabel embedding + `nn.Embedding` |
| `autograd.(*Tape).Apply` | 1,81 dtk (1,1%) | setup tape/RegisterOperations tidak terukur berarti |

Kesimpulan profil: yang diindict adalah jalur data float64 Linear
(salin float32 → konversi []float64 → transpose []float64 → matmul
skalar) dan salinan parameter per langkah, **bukan** pembuatan
tape/context. Amortisasi tape antar langkah sengaja tidak dilakukan:
preseden GGUF mempertahankan tape baru per langkah agar node tidak
menumpuk, dan profil menunjukkan biayanya dapat diabaikan.

Hitung hit/miss temporer (instrumentasi dihapus setelah diagnosis)
membuktikan gerbang jalur cepat baru aktif pada 210/210 panggilan
Linear per token (30 layer × 7 + lm_head), 0 miss, pada model terpin.

## Perubahan

- `src/compute/staged_matmul_transposed.go` (baru): kernel typed
  matmul untuk B tertranspos-contiguous (pola bobot Linear
  [out,in]→view [in,out] strides [1,in]). Membaca view bertipe
  langsung tanpa staging; akumulasi float64 menaik atas k identik
  dengan jalur lama sehingga hasil bit-identical. Dipasang di
  `executeMatMulImpl` sebelum jalur contiguous; pola tak cocok,
  dtype lain, view tak tersedia, atau output beralias → fallback
  jalur lama. Backend SIMD/OpenBLAS menolak B strided di `Supports`,
  sehingga registry tetap memilih backend yang benar.
- `src/nn/linear_fastpath.go` (baru): jalur cepat `Linear.Forward`
  untuk context borrowed-leaves — matmul registry langsung di atas
  storage bobot pinjaman (view transpos tanpa materialisasi), bias
  diteruskan sebagai input ketiga dengan epilog terfusi di kernel
  (ditambahkan dalam float64 sebelum pembulatan akhir, persis jalur
  lama) sehingga hasil **bit-identical termasuk bias**; output leaf
  variable. Context biasa tidak berubah (backward tetap bekerja;
  dibuktikan tes). Koreksi pasca-commit awal: versi pertama menambah
  bias sesudah pembulatan (selisih maksimum 1 ulp); ditegakkan menjadi
  bit-identical lewat epilog bias terfusi pada kernel transposed,
  contiguous typed, dan generik (tes `TestMatMulBiasBitIdenticalT48`).
- `src/transformer/embedding_fastpath.go` (baru): gather baris
  tabel embedding dari storage pinjaman pada context borrowed,
  tanpa menyalin tabel; indeks di luar rentang jatuh ke jalur lama
  yang melaporkan error kanonis. Output bit-identical.
- `src/nn/context.go`: `BorrowedLeaves()` sebagai gerbang jalur cepat
  lintas paket; `ComputeRegistry()` (registry default malas per
  context, dipakai ulang selama context hidup) +
  `ReleaseComputeRegistry()` (lepas idempoten agar backend yang
  dapat ditutup tidak bocor per langkah).
- `src/inference/text_bundle.go`: `forwardBundleModelKV` memakai
  `NewContextWithBorrowedLeaves` (sebelumnya `NewContext` salinan),
  menyelaraskan jalur bundle HF dengan jalur GGUF yang sudah
  borrowed; registry context dilepas setelah langkah. Hal yang sama
  ditambahkan pada dua situs GGUF borrowed yang sudah ada
  (`gguf_kv.go`, `gguf_model_part5.go`).
- `src/interop/hf_incremental_bench_t44_test.go`: harness
  `forwardKVStep` meniru pola produksi baru (borrowed + lepas
  registry).

Kepemilikan (kontrak .agent/rules/02-tensor-memory.md): bobot adalah
pinjaman parameter (tidak pernah ditutup jalur cepat); view transpos
adalah handle view milik panggilan dan ditutup setelah execute;
output Linear adalah tensor baru yang retain-nya dipindah ke tape
lewat `NewVariableBorrowed` lalu handle pemanggil ditutup; output
embedding lewat `variableFromTensor` yang menutup handle sesudah
`NewVariable` menyalin (ukuran aktivasi, bukan bobot). Tidak ada
buffer yang dipertahankan melintasi langkah.

## Before/after lokal (sesi sama, host terkontensi)

Diagnosis temporer (dihapus) mengukur process CPU time per langkah
dalam satu sesi GOMAXPROCS=1 (mode lama vs cepat diselang-selingi,
token per langkah identik):

| Langkah | Lama (process CPU) | Cepat (process CPU) | Rasio |
|---|---:|---:|---:|
| Prefill 5 token (step 0) | 3468,7 ms | 1765,6 ms | 2,0× |
| Decode step 1–3 (median) | 2812,5 ms | 1062,5 ms | 2,6× |

Wall-clock sesi terkontensi (decode median 1996,3 ms pada run final)
**tidak** dibandingkan dengan baseline clean T44.4 2169 ms dan tidak
diklaim sebagai perbaikan wall-clock; verdict clean adalah milik
T48.5 pada host bebas.

Benchmark kernel terisolasi (host terkontensi, indikatif, GOMAXPROCS=1,
varian range-loop final): gate FFN 1×576×1536 0,93 ms (~950M MAC/dtk),
lm_head 1×576×49152 38–43 ms, attn_q 1×576×576 0,26 ms,
square256 17,5–21 ms.

## Evaluasi lane compiled (TASK_33) dan packed (TASK_36)

- Compiled decoder (`nncompile.CompiledDecoderSession`): diukur pada
  model tiny yang sudah ada — decode step terkompilasi 6.852.575 ns/op
  (3 plans compiled) vs eager KV 2.610.350 ns/op. Pada granularitas
  step decode lane terkompilasi **lebih lambat** (overhead plan per
  KVLength); integrasi ke bundleForward (manajemen sesi per bucket,
  seeding parameter per run) tidak diadopsi karena tidak ada bukti
  keunggulan. Butir ini tetap tidak dicentang di TASK_48.md.
- Packed GGUF (TASK_36): mengubah representasi bobot menjadi
  terkuantisasi sehingga numeriknya bukan lane drop-in untuk
  perbandingan terpin float32 dengan gerbang logit 0,05; tetap jalur
  GGUF yang sudah terpisah. Tidak diadopsi untuk lane ini.

## Batas / belum dibuktikan

- Decode tetap jauh di belakang PyTorch eager 41–42 ms/step:
  kernel skalar murni masih sekitar 134M MAC/token dengan akumulasi
  float64 (syarat bit-identical), belum ada kernel SIMD/OpenBLAS
  transpose-B, dan op tape untuk norm/aktivasi/attention masih
  mengonversi aktivasi kecil ke float64. Keputusan Pass/Partial
  untuk workload ini menunggu rerun clean T48.5.
- Tidak ada klaim ranking; label full-forward vs incremental tetap
  persis seperti harness T44.3 (gerbang paritas di dalamnya lulus:
  token greedy [7042 30 7042 314], selisih logit maks 0,000000
  terhadap full-forward pada keempat step).

## Verifikasi

- gofmt bersih pada semua file Go yang diubah/dibuat.
- `go build ./...` PASS (windows/amd64); cross-build CGO_ENABLED=0
  linux/amd64, linux/arm64, windows/amd64 PASS.
- `go vet` PASS pada compute/nn/transformer/inference/interop;
  `go vet -tags=gotorch_blas ./src/compute` PASS.
- `go test ./src/compute ./src/nn ./src/transformer ./src/inference
  -count=1` PASS semua, termasuk tes baru:
  `TestTransposedBMatMulBitIdentical` (bit-identical f32/f64,
  beragam bentuk termasuk ekor ganjil), `TestTransposedBMatMulRelu`,
  `TestTransposedBMatMulCancelledContext`,
  `TestTransposedBMatMulAliasedOutputFallback`,
  `TestLinearFastPathParityT48` (termasuk bukti node-count jalur
  cepat aktif), `TestLinearFastPathShapeErrorT48`,
  `TestLinearNormalContextBackwardT48`,
  `TestContextComputeRegistryLifecycleT48`,
  `TestTokenEmbeddingFastPathParityT48` (bit-identical),
  `TestTokenEmbeddingFastPathOutOfRangeT48`.
- Fokus `GOEXPERIMENT=simd`: tes transposed + fastpath nn PASS.
  Fokus `-tags=gotorch_blas`: tes transposed PASS.
- `TestSmolLM2PinnedIncrementalTimingT44` (interop, checkpoint
  terpin, GOMAXPROCS=1) PASS: semua gerbang paritas lulus.
- `go test -race` tidak dapat berjalan di host Windows ini
  (linker zig gagal menemukan lib `synchronization`); race tetap
  milik Linux CI sesuai matriks yang ada. Tidak ada klaim race dari
  sesi ini.
