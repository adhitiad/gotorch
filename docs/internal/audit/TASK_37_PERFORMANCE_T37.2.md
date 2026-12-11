# TASK_37 T37.2 — Competitive Benchmark Results and Capability-Gap Matrix

> **Status:** T37.2 dilaksanakan 2026-12-11/12 pada satu host lokal.
> Seluruh angka adalah pengukuran **interim dirty-tree** (`git_dirty=true`,
> head `c58eaf0`): cukup untuk verdict per-workload pada host ini dengan
> kriteria materialitas TASK_12 (≥10% pada CV ≤20%), **bukan** baseline
> publishable dan bukan klaim lintas host/platform (itu T37.3). Tidak ada
> ranking framework keseluruhan yang dinyatakan.
> **Kanonik:** TASK.md §3.2 baris TASK_37 / TASK_37.md: T37.2 /
> Off-task: tidak ada.
> **Protokol:** audit T37.0 §5–§6 (`TASK_37_AUDIT_T37.0.md`) dikunci sebelum
> pengambilan data sesi ini. Definisi strata dan verdict (comparable /
> partially comparable / unsupported / not run) mengikuti §5 audit tersebut.

## 1. Harness yang dibangun/dipakai (semua tertahan di repo)

| Framework | Harness tertahan | Versi terukur | Skema output |
|---|---|---|---|
| GoTorch | Kolektor TASK_12 `.github/scripts/collect-benchmarks.ps1` (`results.json` schema `gotorch-benchmark/1`, disalin ke `tools/gotorch-benchmark/inputs/`) + invokasi benchmark tambahan untuk relu/reduction/matmul-256 (`go-extra-benchmarks.txt`), MLP recipe train (`go-training-benchmarks.txt`), dan test timing SmolLM2 env-gated baru `src/interop/hf_checkpoint_bench_t37_test.go` (`go-smollm2-timing-{1t,12t}.txt`) | Go 1.27.4, `GOAMD64=v1`, `CGO_ENABLED=0`, tanpa tag | `gotorch-benchmark/1` (format TASK_12 yang sama; tidak ada format kedua) |
| PyTorch | `tools/pytorch-benchmark/pytorch_benchmark.py` (T12.5, dipakai ulang) + `training_benchmark.py` (W2) + `smollm2_inference_benchmark.py` (W3) — semuanya baru sesi ini kecuali yang pertama | torch 2.15.0+cpu, Python 3.14.5, transformers 5.10.1 (hanya W3) | `pytorch-benchmark/1` |
| Candle | Baru: `tools/candle-benchmark/` (Cargo.lock tertahan) | candle-core 0.11.1, CPU, release opt-3, rustc 1.100.1 | `candle-benchmark/1` |
| Burn | Baru: `tools/burn-benchmark/` (Cargo.lock tertahan) | burn 0.19.0 (burn-tensor 0.19.1) feature `ndarray`, CPU, release opt-3 | `burn-benchmark/1` |
| TensorFlow | Baru: `tools/tensorflow-benchmark/` | tensorflow 2.22.0 (oneDNN aktif, warning default tercatat), Python 3.14.5 | `tensorflow-benchmark/1` |

Harness eksternal adalah direktori terisolasi di luar modul Go (pola
T12.5): tidak diimpor kode Go, tidak dijalankan CI, lisensi ditinjau di
README masing-masing. Instalasi sesi ini (torch CPU + tensorflow ke venv
terisolasi di luar repo, crate Candle/Burn ke cache Cargo lokal) lolos
guard Foster (`foster-oss guard` exit 0 untuk torch dan tensorflow;
`foster-oss check candle-core@0.11.1` dan `burn@0.19.0 --ecosystem cargo`
keduanya exit 0 tanpa vulnerability yang diketahui).

Lingkungan bersama: Windows AMD64, Ryzen 5 5600G (12 logical), RAM
15.3 GB. Power scheme **tidak tercatat** sesi ini (kolektor tidak
merecord-nya) — batasan yang dinyatakan; gerbang CV adalah kontrol noise
penggantinya. Strata thread: 1T dan 12T dilaporkan terpisah untuk setiap
framework eksternal; GoTorch berjalan pada proses `GOMAXPROCS` default
runtime (12) kecuali pengukuran W3 yang keduanya dijalankan eksplisit.

## 2. W1 — Suite tensor/operator CPU bersama (semua empat framework + GoTorch)

Spesifikasi identik di semua harness: pola `seed + ((i%31)-15)/32` f32,
kebenaran diverifikasi terhadap referensi f64 (Go: differential check
internal benchmark) sebelum timing, median dari 5 sampel (Go: 200ms × 5;
eksternal: sampel berautokalibrasi ≥0.2s). Satuan ns/op, lebih kecil
lebih cepat. Go = backend referensi Pure Go (skalar); matmul PyTorch/TF
memakai BLAS vendor dan Candle jalur CPU-rilisnya, jadi baris matmul
adalah perbandingan jalur yang benar-benar dipakai user per framework,
bukan kernel-isolasi — pairing setara-Go untuk matmul adalah jalur
OpenBLAS yang **tidak** diukur sesi ini (celah tercatat di §7).

| Workload | GoTorch Pure Go | PyTorch 1T | Candle 1T | Burn 1T | TensorFlow 1T eager | Tercepat sesi ini |
|---|---:|---:|---:|---:|---:|---|
| elementwise-add n=65536 | 895,456 (CV 0.34%) | 11,034 (0.07%) | 9,731 (0.52%) | 35,782 (0.36%) | 36,998 (0.50%) | Candle |
| elementwise-relu n=65536 | 697,215 (0.52%) | 9,112 (0.20%) | 6,477 (0.71%) | 6,795 (1.30%) | 20,394 (0.50%) | Candle |
| reduction-sum n=1,048,576 | 4,685,736 (4.86%) | 94,056 (0.27%) | 38,670 (0.74%) | 95,085 (0.03%) | 102,611 (0.82%) | Candle |
| matmul f32 64×64 | 263,937 (3.25%) | 8,580 (0.18%) | 5,911 (0.06%) | 15,608 (0.09%) | 44,144 (1.89%) | Candle |
| matmul f32 256×256 | 9,339,360 (2.02%) | 338,991 (0.09%) | 297,632 (0.11%) | 169,521 (0.79%) | 355,806 (0.10%) | Burn |
| mlp-forward batch=1 (64→64→10)* | 58,283 (3.25%) | 26,466 (0.09%) | 2,659 (0.05%) | 7,997 (0.40%) | 328,593 (0.26%) | Candle |

\* Baris MLP **partially comparable**: Go memakai `mlp-small/mixed`
(dtype campuran, benchmark model-level) dan setiap framework memakai
inisialisasi bobotnya sendiri dengan verifikasi komposisi internal —
bentuk operasinya sama, bobotnya tidak identik lintas framework. Overhead
dispatch mendominasi ukuran ini; jangan dibaca sebagai skor model.

Strata 12-thread (eager; GoTorch tidak punya baris 12T terpisah untuk
kernel-kernel ini selain worker-scaling yang sudah tercatat di
`PERFORMANCE_BASELINES.md`):

| Workload | PyTorch 12T | Candle 12T | Burn 12T | TensorFlow 12T eager |
|---|---:|---:|---:|---:|
| elementwise-add | 12,196 (3.63%) | 6,369 (8.68%) | 35,591 (0.32%) | 36,313 (3.26%) |
| elementwise-relu | 9,783 (2.48%) | 5,112 (4.54%) | 6,256 (0.97%) | 20,495 (0.40%) |
| reduction-sum | 32,173 (6.98%) | 39,243 (0.31%) | 95,047 (0.02%) | 101,988 (0.35%) |
| matmul 64×64 | 10,928 (6.71%) | 5,859 (0.11%) | 19,057 (0.21%) | 43,750 (0.36%) |
| matmul 256×256 | 102,192 (1.77%) | 139,280 (9.82%) | 241,389 (0.83%) | 240,678 (0.11%) |
| mlp-forward* | 26,195 (5.16%) | 2,779 (1.02%) | 24,149 (1.01%) | 325,602 (0.24%) |

Mode terpisah yang dicatat, bukan dicampur: PyTorch `torch.compile` gagal
di host ini untuk semua workload kecuali matmul (Inductor membutuhkan
MSVC `cl` yang tidak terpasang) — matmul-64 compile 25,981 ns/op@1T
(waktu compile 0.097s) dan matmul-256 compile 372,898 ns/op@1T (0.144s),
keduanya lebih lambat dari eager sebelum waktu compile dihitung.
TensorFlow `tf.function` (graph) pada 1T: add 143,901; relu 136,120;
sum 192,052; matmul-64 138,322; matmul-256 449,005; mlp-forward 165,879;
mlp-train-step 185,266 ns/op — overhead tracing/dispatch mendominasi
operasi kecil, sesuai pola yang sama.

**Verdict W1 (per workload, ambang ≥10% pada CV ≤20% — semua CV sesi ini
≤9.82%, jadi trustworthy):** GoTorch Pure Go **tidak menang pada workload
W1 mana pun** sesi ini. Selisih terhadap tercepat per workload: add ≈141×
(Candle-12T), relu ≈136×, sum ≈146× (PyTorch-12T), matmul-64 ≈45×,
matmul-256 ≈55× (Burn-1T terhadap PyTorch-1T pun GoTorch ≈28× tertinggal),
mlp-forward ≈22× dengan caveat pairing di atas. Ini konsisten dengan
matriks interim 2026-12-11, yang kini digantikan angka tertahan-di-repo
dengan verifikasi keluaran untuk semua framework (matriks interim itu
timing-only untuk Candle/Burn dan skripnya tidak tertahan).

## 3. W2 — NN training step (spesifikasi bersama PyTorch↔TensorFlow)

Satu langkah SGD penuh (forward+backward+update, loss sum-of-squares,
lr=0.01) pada MLP 64→64→10 batch=1 dengan inisialisasi/data/target
NumPy `RandomState(1234)` yang **sama persis** di kedua harness
(`tools/pytorch-benchmark/training_benchmark.py`,
`tools/tensorflow-benchmark/tf_benchmark.py` workload
`mlp-train-step-batch1`); gradien terverifikasi finite dan W1 berubah
sebelum timing.

| Framework | eager 1T | eager 12T | graph/compile 1T |
|---|---:|---:|---:|
| PyTorch | 203,025 (CV 0.19%) | 215,146 (0.20%) | compile **failed** (MSVC `cl` tidak ada) |
| TensorFlow | 2,098,048 (0.61%) | 2,091,274 (0.46%) | graph 185,266 (0.31%) |
| GoTorch | `BenchmarkMLPRecipeTrain` median 1,991,990 (CV 5.40%) — **workload berbeda** (resep MLP penuh: 2 epoch × 8 sampel termasuk koleksi data) | — | — |
| Candle / Burn | **not run** — harness training tidak dibangun sesi ini (lihat §6) | | |

Verdict W2: pada spesifikasi yang sama, TF eager ≈10.3× lebih lambat
dari PyTorch eager untuk step sekecil ini (overhead GradientTape eager);
TF graph ≈ setara PyTorch eager. Baris GoTorch **partially comparable**
saja (workload berbeda) dan tidak dipakai untuk verdict — tidak ada
benchmark Go dengan inisialisasi identik, yang dicatat sebagai celah
harness Go, bukan sebagai angka kompetitif.

## 4. W3 — Decoder inference SmolLM2-135M terpin (GoTorch vs PyTorch)

Checkpoint yang sama persis (digest terverifikasi kedua sisi), prompt
token-ID yang sama `[504 3575 282 4649 314]`, konversi BF16→F32 di
kedua sisi, greedy full-forward, dan gerbang correctness identik
(argmax pertama 7042 "Paris", logit dalam 0.05 dari 15.965490341186523,
empat token `[7042 30 7042 314]`) — kedua sisi lulus gerbang itu sebelum
timing dikutip. PyTorch memakai `transformers` 5.10.1
`AutoModelForCausalLM(dtype=float32)`; upaya implementasi Llama manual
murni-PyTorch sesi ini **gagal** gerbang (menghasilkan token salah) dan
tidak dipakai — kegagalan itu dicatat di sini dan di docstring harness
penggantinya; angka manual tidak ada karena versi manualnya tidak pernah
lulus correctness.

| Metrik (median) | GoTorch 1T | GoTorch 12T | PyTorch 1T | PyTorch 12T |
|---|---:|---:|---:|---:|
| Load checkpoint (dinding) | 5,382.6 ms | 5,411.8 ms | 159.1 ms | 215.6 ms |
| — fase shard_reads / conversion / binding (Go saja) | 1,227.7 / 1,907.7 / 608.0 ms | 1,295.1 / 1,953.1 / 600.8 ms | (di dalam load) | (di dalam load) |
| Forward prompt pertama (TTFT) | 2,398.5 ms | 2,288.1 ms | 81.0 ms | 72.5 ms |
| Langkah generate (full-forward) | 2,608.3 ms | 2,428.5 ms | 85.8 ms | 76.2 ms |
| Memori setelah/saat load | heapAlloc 3,236,684,152 B (bukan RSS) | heapAlloc 2,418,855,768 B (bukan RSS) | RSS puncak saat load 2,014,830,592 B (Δ +1,527,775,232 B atas baseline impor) | RSS puncak saat load 2,068,844,544 B (Δ +1,579,614,208 B) |

Konversi dipisah pada sisi Go (fase `conversion` ±1.9s dari total load
±5.4s — biaya user end-to-end GoTorch untuk checkpoint BF16 ini);
transformers tidak mengekspos fase konversi, jadi 159.1/215.6 ms adalah
load termasuk konversi. TTFT PyTorch ≈30× lebih cepat dari GoTorch pada
host yang sama; langkah generate ≈31×. Perbedaan ini adalah kondisi
terukur host+jalur sesi ini (Go: jalur HF eager tape-per-forward
full-recompute; PyTorch: kernel vendor), bukan klaim umum tentang
framework mana pun di luar workload ini. Sebagai turunan langsung dari
median langkah full-forward di atas, throughput generate setara
≈0.38 token/s pada GoTorch 1T dan ≈11.7 token/s pada PyTorch 1T
(bukan pengukuran streaming/KV tambahan). Helper Go baru yang tertahan:
`TestSmolLM2PinnedInferenceTimingT37` (`src/interop/hf_checkpoint_bench_t37_test.go`).

Catatan kejujuran strata: load PyTorch 12T (215.6 ms) lebih lambat dari
1T (159.1 ms) — dalam band materi ≥10% tetapi load adalah operasi
didominasi I/O/decode yang tidak seharusnya diskalakan thread; kedua
angka dilaporkan apa adanya dari 3 load run, bukan dipilih yang lebih
baik.

## 5. W4–W7 — status per workload

| ID | GoTorch | PyTorch | Candle | Burn | TensorFlow |
|---|---|---|---|---|---|
| W4 SFT decoder | Terukur internal (T37.1: tier terpin loss 1.8833→1.4418) | **not run**: harness SFT decoder tidak dibangun sesi ini; manual training loop pada bobot yang sama secara teknis mungkin, tetapi tidak dibuktikan | **not run**: tidak ada harness spike sesi ini | **not run**: tidak ada jalur HF decoder yang tertahan sesi ini | **not comparable**: tidak ada jalur native untuk checkpoint HF ini (pre-classified audit T37.0 §5); konversi tidak dibangun |
| W5 LoRA | Terukur internal (T37.1: eval 1.8833→1.7860, adapter 954686 B) | **not run**: spesifikasi numerik bersama sudah didefinisikan (audit T37.0 §5) tetapi harness tidak dibangun sesi ini | **not run** (alasan sama) | **not run** (alasan sama) | **not comparable** (alasan W4) |
| W6 GGUF packed | Terukur internal (T37.1/T36.4: packed vs dense, token identik; load/bind packed 1.64s vs dekuantisasi dense 118.4s satu run (T36.4); prefill tracer rata-rata 1,079ms dan decode 264.6ms/token packed (T37.1)) | **not comparable (excluded)**: tidak menjalankan kernel GGUF packed (§5 audit T37.0) | excluded | excluded | excluded |
| W7 eager vs compiled/graph | Terukur internal (TASK_33: functional, tidak lebih cepat) | compile gagal MSVC untuk kecil; matmul tercatat di §2 (strata terpisah) | backend/fusion: tidak dibangun sebagai strata compiled sesi ini | idem | graph tertukur W1/W2 sebagai strata terpisah (§2–§3) |

Tidak ada baris di atas yang diam-diam dihilangkan: setiap
framework/workload berstatus comparable / partially comparable /
unsupported / not run dengan alasan. Tidak ada substitusi model,
presisi, dataset, atau objektif yang dilakukan untuk mengisi tabel.

## 6. Capability-gap matrix (ringkasan)

| Kapabilitas | Keadaan sesi ini |
|---|---|
| Kernel tensor bersama (W1) | Terukur kelimanya; GoTorch Pure Go tertinggal besar pada host ini (§2) |
| Training step terstandar (W2) | PyTorch↔TF terukur spec-matched; Go tidak punya benchmark inisialisasi-identik |
| Inferensi decoder nyata (W3) | GoTorch↔PyTorch terukur comparable dengan gerbang token identik; Candle/Burn/TF not run/excluded sesuai §5 |
| SFT/LoRA decoder lintas-framework (W4/W5) | Hanya GoTorch internal; harness eksternal adalah pekerjaan spike lanjutan, bukan kegagalan diam |
| GGUF terkuantisasi (W6) | Internal GoTorch saja secara desain (tidak ada kernel pembanding sepadan) |
| Compiled/graph (W7) | PyTorch compile-tidak-tersedia di host Windows ini (MSVC absen) adalah limitasi host, dicatat per workload; TF graph terukur; Go compiled functional-not-faster (TASK_33) |

## 7. Limitasi dan celah yang dinyatakan

1. **Dirty-tree satu host.** Semua angka sesi ini interim; syarat
   publishable (tree bersih + native CI) belum terpenuhi. Nilai yang
   dapat dipertahankan sesi ini adalah verdict per-workload pada host
   ini dengan CV terukur, bukan baseline lintas sesi.
2. **Matmul Go belum berpasangan setara.** Baris matmul Go memakai
   backend referensi skalar; pasangan setara vendor-BLAS di sisi Go
   adalah jalur OpenBLAS (`-tags=gotorch_blas`), yang tidak diukur sesi
   ini karena host tidak memiliki library terkonfigurasi.
3. **Power scheme tidak tercatat** sesi ini; drift antar-sesi pada host
   ini tercatat ±10% di `PERFORMANCE_BASELINES.md`, dan gerbang CV
   ≤20% adalah penjaganya.
4. **Memori W3 tidak sebanding penuh lintas framework**: PyTorch RSS
   puncak saat load disampel (psutil, interval 10ms, §4), GoTorch hanya
   mencatat `heapAlloc` (bukan RSS — RSS proses Go untuk jalur ini belum
   diinstrumentasikan; RSS GGUF internal ada di record T37.1), dan
   TF/Candle/Burn tidak disampel. Jangan dibandingkan sebagai metrik
   yang sama.
5. **SFT/LoRA eksternal dan spike decoder Candle/Burn** belum dibangun;
   statusnya not run dengan alasan di §5, bukan unsupported secara
   prinsip (kecuali TF-W3/W4 sebagaimana dipraklasifikasi).
6. **Versi masa depan di lingkungan ini**: torch 2.15.0+cpu, tensorflow
   2.22.0, transformers 5.10.1, candle-core 0.11.1, burn 0.19.0, dan
   rustc 1.100.1 adalah versi yang benar-benar terukur; jangan dikutip
   sebagai versi ekosistem secara umum.

## 8. Artefak mentah yang tertahan

- Go: `tools/gotorch-benchmark/inputs/` (`results.json` skema
  `gotorch-benchmark/1` + `summary.md` + tiga log benchmark tambahan +
  dua log timing SmolLM2).
- PyTorch: `tools/pytorch-benchmark/results-t37-{1t,12t}.json`,
  `results-training-t37-{1t,12t}.json`,
  `results-smollm2-t37-{1t,12t}.json`.
- Candle: `tools/candle-benchmark/results-t37-{1t,12t}.json` + `Cargo.lock`.
- Burn: `tools/burn-benchmark/results-t37-{1t,12t}.json` + `Cargo.lock`.
- TensorFlow: `tools/tensorflow-benchmark/results-t37-{1t,12t}.json`.

Semua median pada §2–§4 dapat diregenerasi dari artefak tersebut dengan
perintah di README harness masing-masing.
