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

- Compiled decoder (`nncompile.CompiledDecoderSession`): bukti awal
  pada model tiny (hidden 8) menunjukkan decode terkompilasi
  6.852.575 ns/op vs eager KV 2.610.350 ns/op — tetapi skala tiny
  didominasi overhead dan tidak cukup untuk menolak lane ini.
  Evaluasi skala menengah yang sesungguhnya (benchmark baru di
  `src/nncompile/decoder_bench_test.go`) menunjukkan penyebab
  dominannya: lowering memancarkan node `Transpose(weight)` yang
  dieksekusi executor per langkah lewat kernel transpose generik
  per-elemen (82,6% cum profil sized compiled). Perbaikan di
  `src/compiler/cpu_executor.go`: transpose rank-2 swap dieksekusi
  sebagai view metadata tanpa salinan; matmul konsumen membaca B
  tertranspos lewat kernel typed T48.4. Sesudah perbaikan, pada
  skala sized (hidden 128, 2 layer, f64) compiled 16,0–21,1 ms/step
  vs eager 17,0–18,3 ms/step — **paritas**, dari sebelumnya
  83–84 ms (5× lebih lambat). Pada skala SmolLM2-shaped
  (hidden 576, 4 layer, f32) compiled masih 82–123 ms/step vs
  eager jalur cepat produksi 29–46 ms/step (~2,7×): profil
  menunjukkan sisa gap adalah overhead per-op executor compiler
  (di luar lingkup berkas T48.4; milik workstream TASK_33/P7),
  bukan lagi salinan transpose. Integrasi sesi compiled ke
  bundleForward (manajemen bucket per panjang KV) tidak diadopsi
  di T48.4 karena belum ada bukti keunggulan di skala pinned;
  butir ini tetap tidak dicentang di TASK_48.md.
- Packed GGUF (TASK_36): mengubah representasi bobot menjadi
  terkuantisasi sehingga numeriknya bukan lane drop-in untuk
  perbandingan terpin float32 dengan gerbang logit 0,05; tetap jalur
  GGUF yang sudah terpisah. Tidak diadopsi untuk lane ini.

## Kernel SIMD transpose-B (lanjutan T48.4, commit sesudahnya)

Kernel scalar murni ternyata memang bukan batas akhir: matmul
transposed-B kini memiliki kernel SIMD amd64
(`simdMatMulTransposedFloat32/64` di `simd_backend_amd64a.go`,
dipilih registry untuk pola transpose-B ≥512K MAC termasuk bentuk
bias tiga-input; arm64 tetap fallback referensi). Kernel memakai
dot-product dengan empat akumulator parsial float64 (kelas
k mod 4, jumlah akhir `((p0+p1)+(p2+p3))` + ekor skalar menaik,
bias dalam float64 sebelum pembulatan): kelas presisinya tetap
float64 — jauh lebih akurat terhadap nilai eksak daripada SGEMM
float32 kompetitor — tetapi urutan jumlahnya terdokumentasi dan
**tidak** bit-identical terhadap akumulasi sekuensial scalar.
Bit-identity jalur scalar tetap dipin oleh tes compute pada
backend referensi langsung; jalur registry diuji dalam toleransi
resmi matmul. Bukti kecepatan terisolasi (host terkontensi,
rasio back-to-back sesi yang sama): bentuk decode 1×576×1536
1.888M vs 973M MAC/dtk scalar (1,94×), lm_head 1×576×49152
825M vs 485M MAC/dtk (1,70×); bentuk kecil 64×64 kalah sehingga
ambang 512K MAC mengembalikannya ke referensi. Uji terpin
SmolLM2 dengan build SIMD (`GOEXPERIMENT=simd`) tetap lulus semua
gerbang paritas (token identik, selisih logit 0,000000 pada
presisi cetak 1e-6) dengan median decode wall-clock terkontensi
2095,9 ms — tidak berubah dari build scalar pada host yang sama
karena hog proses tak terkait masih memenuhi 100% CPU.

## Batas / belum dibuktikan

- Decode tetap jauh di belakang PyTorch eager 41–42 ms/step pada
  proyeksi host bebas sekalipun: lantai memori membaca seluruh
  bobot (±537 MB/token) saja sudah orde puluhan ms pada 1 thread,
  dan op tape untuk norm/aktivasi/attention masih mengonversi
  aktivasi kecil ke float64. Kernel SIMD di atas mempersempit gap
  kernel murni ±1,7–1,9×, tetapi ekspektasi jujurnya decode masih
  Partial pada rerun clean T48.5. Keputusan Pass/Partial resmi
  untuk workload ini menunggu rerun clean di host bebas (perintah
  tercatat di audit TASK_48_MATMUL_T48.3.md); sesi terkontensi
  tidak menghasilkan verdict.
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
