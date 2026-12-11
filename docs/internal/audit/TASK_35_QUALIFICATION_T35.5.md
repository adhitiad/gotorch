# TASK 35 — Qualification Record T35.5: End-to-End LoRA

> **Status:** Dua tier dieksekusi lokal pada 2026-12-11 dan lulus:
> tier CI tiny tied Llama (selalu jalan) dan tier env-gated
> SmolLM2-135M terpin (fixture diunduh pada revisi terpin yang sama
> dengan TASK_32; test melewati tanpa fixture dan CI tidak
> mengunduh). Native CI belum dijalankan untuk perubahan ini —
> tidak ada commit/push yang diinstruksikan; status itu dicatat
> eksplisit, bukan diklaim.
>
> **Klasifikasi:** Kanonik `TASK_35.md` T35.5 / audit T35.0 §4.

## 1. Lingkungan dan perintah

- Host: AMD Ryzen 5 5600G, 16 GiB, Microsoft Windows NT 10.0.28000.0
  amd64; Go 1.27.4 windows/amd64; jalur Pure Go (tanpa Python/CGo).
- Tier CI:
  `go test ./src/training/ -count=1 -run TestT35LoRALoadedCheckpointTrainsEndToEnd -v`
- Tier SmolLM2:
  `GOTORCH_SMOLLM2_CHECKPOINT_DIR=<snapshot terpin> go test ./src/training/ -count=1 -timeout 30m -run TestT35SmolLM2PinnedLoRAQualification -v`
  Test memverifikasi SHA-256 kedelapan file snapshot terhadap pin
  TASK_32 sebelum berjalan (revision
  `83212e1e2b3cfd6958f3707877bb878945dea8ee`).

## 2. Tier CI — tiny tied Llama lewat jalur SafeTensors TASK_32

Konfigurasi: checkpoint sintetis tied (vocab 260, hidden 8, 2 layer,
Float32) ditulis dan dimuat lewat `LoadExecutableHuggingFaceCheckpoint`;
LoRA rank 2 alpha 4 (scaling 2) pada query+value setiap layer dengan
RNG seed 11; data fixture instruction `chatml/1` yang sama dengan
tier TASK_34 (2 record); recipe Adam lr 0.2, seed 7, 100 epoch.

Hasil terukur (run 2026-12-11):

- Loss epoch pertama 5.559848 → epoch terakhir 5.557778;
  eval loss setelah training 5.557768. **Penurunan sangat kecil
  secara struktural**: embedding/LM-head tied dan FFN beku mendominasi
  output fixture acak (loss awal ≈ ln(260)), dan hanya delta q+v
  rank-2 yang bergerak. Tier ini membuktikan wiring dan lifecycle
  (gradien benar menurut FD di T35.2, B berubah dengan
  max|B| = 19.69 dari nol), bukan kapasitas menghafal atau kualitas
  model — klaim kualitas tidak dibuat.
- Parameter trainable: 8 tensor (A/B × q/v × 2 layer), 112 elemen.
- Setiap parameter model setelah training dibandingkan bit-exact
  terhadap snapshot sebelum training: **tidak berubah satu pun**.
- Ukuran file adapter mandiri: 3012 byte. Waktu 100 epoch ≈ 1.0–1.2 s;
  `TotalAlloc` selama training ≈ 1.77 GB yang tertahan tape
  (node tape append-only adalah keterbatasan TASK_34 yang sudah
  tercatat; bukan regresi T35).
- Reload: model segar + injeksi ulang + `LoadAdapterFile` dengan
  identitas yang sama mereproduksi eval loss dalam ≤1e-6; checkpoint
  v4 yang dipulihkan setelah B diganggu manual juga mereproduksi
  eval loss yang sama dalam ≤1e-6.
- Overhead inferensi (`BenchmarkLoRAOverheadF32`, batch 32, in/out
  16, Float32, host yang sama, 200 iterasi): base 30682 ns/op
  (42518 B/op, 151 allocs/op) vs LoRA rank 4 98452 ns/op
  (172763 B/op, 872 allocs/op) — sekitar 3.2× pada shape tiny ini,
  didominasi overhead tetap op tape per proyektor; angka ini bukan
  jaminan rasio pada shape model nyata.


## 3. Tier SmolLM2-135M terpin (env-gated)

Konfigurasi: snapshot terpin TASK_32 (single-file BF16, tied),
LoRA rank 4 alpha 8 (scaling 2) pada query+value 30 layer
(60 wrapper, 230400 elemen trainable), 1 record instruction,
SGD lr 0.005 + clip 1.0, 2 epoch — resep yang sama dengan tier
SFT TASK_34 agar biaya backward sebanding.

Hasil terukur (run 2026-12-11, total test 100.27 s):

- Digest kedelapan file snapshot cocok dengan pin TASK_32.
- Loss per epoch: 1.883262 → 1.833968; eval loss sebelum training
  1.883262, sesudah training 1.785963. Penurunan nyata tetapi
  kecil dalam 2 step — tidak ada klaim kualitas dari 2 step ini.
- Waktu training 2 step: 23.74 s pada host di atas.
- Embedding beku: nilai sampel (indeks 0, 1000, 123456) tidak
  berubah bit-exact; B wrapper pertama berubah. (Pemeriksaan base
  pada tier ini bersifat sampel, berbeda dari pemeriksaan
  bit-exact penuh pada tier CI.)
- File adapter mandiri: 954686 byte untuk 230400 elemen Float32.
- `evalLoaded = evalRestored = 1.7859634966201152` — identik persis
  dengan eval setelah training (diff 0 ≤ toleransi 1e-6): reload
  file adapter ke model segar dan restore checkpoint v4 keduanya
  mereproduksi keadaan hasil training.

## 4. Matriks yang terkualifikasi (dan yang tidak)

Terkualifikasi oleh record ini: dense Float32 llama-family
(`llama`/`LlamaForCausalLM` lewat loader TASK_32), proyektor
`*nn.Linear` query+value (injektor juga mendukung key/output/FFN
tetapi matriks kualifikasi pertama adalah q+v), eager CPU Pure Go,
Windows AMD64 lokal. Tier CI berjalan di CI; tier SmolLM2 hanya
berjalan dengan fixture terpin yang disediakan operator.

Tidak terkualifikasi: QLoRA/NF4, arsitektur selain keluarga
llama TASK_32, dtype selain Float32 pada jalur recipe, dropout
adapter, training dengan adapter disabled/merged, porting adapter
lintas revisi model, compiled backward, dan throughput kompetitif
untuk model besar (biaya backward tetap melewati model beku penuh).

## 5. Verifikasi penuh pada perubahan ini

- `go build ./...` lulus, termasuk `CGO_ENABLED=0` cross-build
  Windows AMD64, Linux AMD64, Linux ARM64.
- `go test ./... -count=1` lulus semua paket (tier SmolLM2
  melewati tanpa env di run ini; tier tersebut dieksekusi terpisah
  dengan env pada §3).
- `go test -race ./src/peft/ ./src/training/` lulus dengan
  `CC=gcc` (MinGW-W64 gcc 16.2.0).
- `go vet ./...` lulus; `gofmt -l .` bersih.
- Benchmark smoke `src/peft` + `src/training` (`-benchtime=5x`)
  lulus tanpa kegagalan; `BenchmarkLoRAOverheadF32`
  (`-benchtime=200x`) memberi angka overhead pada §2.
- `validate-docs.ps1` (PowerShell) lulus:
  "Validasi dokumentasi dan cakupan API lulus."
- Native CI (Windows/Linux AMD64 + Linux ARM64, SIMD, race Linux,
  OpenBLAS) **belum** dijalankan untuk perubahan ini karena tidak
  ada instruksi commit/push; checklist T35.5 dicentang berdasarkan
  bukti lokal di atas dan status header TASK_35 mencatat hal itu.
