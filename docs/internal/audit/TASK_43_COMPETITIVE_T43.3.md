# TASK_43 T43.3 — Competitive Benchmark Evidence Record

> **Status:** T43.3 dilaksanakan 2026-12-13 sebagai record bukti di atas
> harness TASK_12 dan protokol TASK_37 yang sudah ada. Tidak ada harness,
> skema hasil, atau format benchmark baru yang dibuat (non-goal TASK_43 §5).
> §3 mengutip pengukuran tertahan TASK_37 T37.2 (2026-12-11/12, satu host,
> tree kotor interim); §7 adalah run baru sesi T43.3 (2026-12-13) dengan
> harness dan pin yang sama untuk workload W1/W2/W3, yang artefak mentahnya
> tertahan sebagai `results-t43-*.json` di setiap direktori harness dan
> `tools/gotorch-benchmark/inputs-t43/`. Untuk setiap workload, tidak ada ranking global
> yang dinyatakan.
> **Kanonik:** TASK.md §3.3 (konvergensi TASK_3–TASK_43) / TASK_43.md: T43.3 /
> Off-task: tidak ada.
> **Protokol yang dipakai ulang:** TASK_12 §2 (korektness dulu, konfigurasi
> identik, strata terpisah) dan audit T37.0 §5–§6 sebagaimana dieksekusi
> T37.2 (`TASK_37_PERFORMANCE_T37.2.md`). Kolektor Go tetap
> `gotorch-benchmark/1`; harness eksternal tetap skema terisolasi
> per-framework di bawah `tools/`.

## 1. Artefak mentah yang menjadi bukti

Semua artefak di bawah ini tertahan di repo dan keberadaannya diverifikasi
oleh `TestT43RetainedBenchmarkArtifacts` (`src/interop/competitive_evidence_t43_test.go`),
termasuk skema, kunci metadata lingkungan, strata thread (1T vs 12T), status
`failed` yang dipertahankan, dan pemisahan fase pada hasil SmolLM2.

| Framework | Artefak mentah | Skema |
|---|---|---|
| GoTorch | `tools/gotorch-benchmark/inputs/results.json` | `gotorch-benchmark/1` |
| PyTorch | `tools/pytorch-benchmark/results-t37-1t.json`, `results-t37-12t.json`, `results-training-t37-{1t,12t}.json`, `results-smollm2-t37-{1t,12t}.json` | `pytorch-benchmark/1` |
| TensorFlow | `tools/tensorflow-benchmark/results-t37-1t.json`, `results-t37-12t.json` | `tensorflow-benchmark/1` |
| Candle | `tools/candle-benchmark/results-t37-1t.json`, `results-t37-12t.json` | `candle-benchmark/1` |
| Burn | `tools/burn-benchmark/results-t37-1t.json`, `results-t37-12t.json` | `burn-benchmark/1` |

Hasil `results-t37-1t.json` adalah contoh strata 1-thread yang dikutip
tabel di bawah; pasangannya `results-t37-12t.json` merekam strata 12-thread
yang sama dengan spesifikasi identik.

## 2. Pencocokan konfigurasi (yang benar-benar dicocokkan, yang tidak)

Verdict per workload mengikuti strata T37.2 §5: comparable, partially
comparable, unsupported, atau not run — dengan alasan presisi bila tidak
comparable. Ringkasan pencocokan:

- **W1 tensor/operator bersama:** pola data, bentuk, dtype, dan verifikasi
  keluaran identik; thread dipisah 1T/12T; compile/graph adalah strata
  terpisah (PyTorch compile gagal di host Windows ini karena MSVC `cl`
  absen — kegagalan dipertahankan sebagai baris `failed` di artefak),
  bukan dicampur ke eager.
- **W2 training step:** PyTorch↔TensorFlow spec-matched (inisialisasi,
  data, target NumPy `RandomState(1234)` yang sama). Baris GoTorch adalah
  workload resep berbeda sehingga hanya partially comparable dan tidak
  dipakai untuk verdict.
- **W3 decoder SmolLM2 terpin:** checkpoint, digest, prompt token-ID,
  konversi BF16→F32, dan gerbang token identik kedua sisi sebelum timing
  dikutip. Fase dipisah: load (termasuk fase shard_reads/conversion/
  binding di sisi Go), TTFT/prefill langkah pertama, dan langkah generate;
  memori Go adalah `heapAlloc`, memori PyTorch adalah RSS puncak saat
  load — keduanya tidak dibandingkan sebagai metrik yang sama.
- **W4/W5 SFT/LoRA, W6 GGUF packed, W7 compiled:** status per
  framework/workload dipertahankan persis dari matriks T37.2 §5 (not run
  dengan alasan, atau excluded dengan alasan praklasifikasi). Tidak ada
  model, presisi, dataset, atau objektif substitusi yang dibangun untuk
  mengisi sel kosong.

Konstrain pencocokan yang tetap dinyatakan sebagai limitasi sesi T37.2:
satu host, tree kotor interim, power scheme tidak tercatat (gerbang CV
≤20% adalah kontrol noise pengganti), jalur matmul Go tanpa pasangan
OpenBLAS yang terukur sesi itu, dan memori lintas framework tidak
seunit. Angka sesi ini karena itu tidak dibaca sebagai baseline
publishable lintas sesi dan tidak ada ranking global yang diturunkan
darinya; verdict yang dapat dipertahankan tetap per-workload pada host
dengan konfigurasi persis seperti tertulis di T37.2 §2–§4.

## 3. Angka yang dikutip (T37.2, bukan pengukuran sesi T43.3)

Median ns/op W1 dan median ms W3 dikutip apa adanya dari record T37.2;
per-workload GoTorch Pure Go tidak menang pada workload W1 mana pun sesi
itu, dan TTFT/generate SmolLM2 PyTorch ±30× lebih cepat dari GoTorch pada
host yang sama (jalur HF eager tape-per-forward versus kernel vendor).
Rincian, dispersi (CV%), dan derivasi throughput setara ada di
`TASK_37_PERFORMANCE_T37.2.md` §2–§4 dan dapat diregenerasi dari artefak
§1 di atas. T43.3 tidak mengulang klaim itu sebagai klaim framework umum
dan tidak mengubah satu pun verdict per-workload tersebut.

## 4. Pengukuran fase artefak lokal sesi ini (GoTorch saja)

Untuk membayar fase conversion/load secara terpisah pada permukaan
interoperabilitas TASK_43 sesi ini, benchmark lokal berikut dijalankan
pada host yang sama dengan suite T43.2 (detail lingkungan dan perintah
ada di record conformance T43.2): `BenchmarkT43SafetensorsMarshal`
(konversi/serialisasi), `BenchmarkT43CorpusSafetensorsLoad` (load:
inspect/open/read tensor korpus), dan `BenchmarkT43CorpusRawLoad`
(load raw-manifest). Angka sesi ini dicatat di §5 setelah eksekusi dan
hanya dipakai sebagai observasi fase lokal GoTorch — bukan perbandingan
dengan framework mana pun, karena tidak ada harness eksternal yang
dijalankan sesi ini untuk workload artefak tersebut. Fase compile tidak
berlaku untuk jalur artefak eager ini dan dinyatakan tidak diukur
(bukan nol). Fase prefill/decode untuk model nyata tetap milik record
T37.1/T37.2 (W3/W6), bukan diukur ulang di sini.

## 5. Hasil fase lokal sesi T43.3

Perintah (2026-12-13, host yang sama dengan suite T43.2):

```powershell
go test ./src/interop -run=NONE -bench='BenchmarkT43' -benchtime=100x -count=3 -benchmem
```

Lingkungan: go1.27.4, windows/amd64, `GOAMD64=v1`, `CGO_ENABLED=0`,
GOMAXPROCS=12 (sufiks `-12` pada nama benchmark), CPU `AMD64 Family 25
Model 80 Stepping 0, AuthenticAMD`. Framework benchmark Go melakukan
kalibrasi/warm-up bawaannya sebelum pengukuran; setiap baris di bawah
adalah median dari 3 run × 100 iterasi. Log mentah run yang dikutip
tertahan di `tools/gotorch-benchmark/inputs-t43/phase-benchmarks.txt`
(dijalankan ulang 2026-12-13 untuk audit pasca-commit; median tabel
mengikuti log tertahan ini).

| Fase | Benchmark | Median sesi ini | Alokasi median |
|---|---|---:|---:|
| Conversion (serialisasi) | `BenchmarkT43SafetensorsMarshal` (satu tensor f32 [64,64]) | 20,037 ns/op | 87,879 B/op, 23 allocs/op |
| Load (inspect/open/read) | `BenchmarkT43CorpusSafetensorsLoad` (fixture `single-f32`, baca `a.weight`) | 397,145 ns/op | 17,054 B/op, 207 allocs/op |
| Load (manifest + digest) | `BenchmarkT43CorpusRawLoad` (fixture raw `tiny`, baca `a.weight`) | 3,204,636 ns/op | 42,435 B/op, 554 allocs/op |

Ketiga angka ini adalah observasi fase artefak skala fixture pada host
sesi ini. Fase compile tidak berlaku untuk jalur parser eager ini
(dinyatakan tidak diukur, bukan nol); prefill/decode/steady-state model
nyata tetap bukti T37.1/T37.2 pada §3. Angka raw-load yang jauh lebih
besar dari safetensors-load mencerminkan verifikasi digest per berkas dan
per tensor pada jalur raw-manifest, bukan klaim kecepatan relatif antar
format untuk checkpoint nyata.

## 6. Kegagalan dan kasus unsupported yang dipertahankan

- PyTorch `torch.compile` gagal untuk workload kecil di host referensi
  (Inductor membutuhkan MSVC `cl`) — baris `failed` tertahan di artefak,
  bukan dihapus (§1).
- Upaya implementasi Llama manual murni PyTorch pada T37.2 gagal gerbang
  token dan tidak dipakai; angka manual tidak ada karena versi manual
  tidak pernah lulus correctness (T37.2 §4).
- SFT/LoRA decoder lintas framework (W4/W5): harness eksternal not run
  dengan alasan di matriks T37.2 §5; TensorFlow not comparable untuk
  checkpoint HF itu (tidak ada jalur native).
- MLX: tidak ada runtime MLX yang dapat dimuat di host Windows ini;
  package MLX tetap data-only (TASK_40), dan tidak ada benchmark MLX.
- Candle/Burn: training dan decoder inference tidak dibangun sebagai
  strata terukur (W2/W3 excluded/not run dengan alasan).

## 7. Run baru sesi T43.3 (2026-12-13, W1/W2 dieksekusi ulang)

Lingkungan: host yang sama (Windows AMD64, Ryzen 5 5600G, 12 logical CPU).
Go: go1.27.4, `CGO_ENABLED=0`, `GOAMD64=v1`, tanpa tag build; kolektor
TASK_12 (`collect-benchmarks.ps1`, benchtime 200ms × 5) menulis
`tools/gotorch-benchmark/inputs-t43/results.json` (`git_dirty=true`,
head `6aede80`). Python 3.14.5; venv terisolasi baru di
`tools/pytorch-benchmark/.venv` dan `tools/tensorflow-benchmark/.venv`
(direktori ter-ignore, dibuat sesi ini) setelah Foster guard exit 0
untuk `torch==2.15.0` (CPU index dari `requirements.txt` repo),
`tensorflow==2.22.0`, dan `numpy==2.4.6` (dependensi training harness
PyTorch). Candle/Burn: binary rilis dibangun ulang offline dari sumber
dan `Cargo.lock` tertahan yang tidak berubah (`cargo build --release
--offline`), strata via `RAYON_NUM_THREADS`. Power scheme tetap tidak
tercatat (limitasi §2 dipertahankan). **W3 dieksekusi ulang pada sesi
ini:** snapshot SmolLM2 terpin diunduh pada revisi immutable
`83212e1e…` ke direktori di luar repo (tidak di-vendor), dan digest
kedelapan berkasnya cocok dengan pin di
`src/interop/hf_checkpoint_qual_test.go` (model.safetensors 269.060.552
byte, SHA-256 `5af571cb…968ab8c`) sebelum load apa pun. Sisi Go memakai
kualifikasi terpin plus harness timing yang sama (`CGO_ENABLED=0`,
strata `GOMAXPROCS=1/12`); sisi PyTorch memakai venv benchmark yang sama
ditambah `transformers==5.10.1` + `psutil==7.2.2` setelah Foster guard
exit 0. Hasil W3 ada di §7.1; pada W1/W2 conversion memang tidak berlaku
(tensor in-memory identik di kedua sisi).

### W1 — median ns/op sesi ini (CV%), strata 1T

| Workload | GoTorch Pure Go | PyTorch eager | Candle | Burn | TensorFlow eager |
|---|---:|---:|---:|---:|---:|
| elementwise-add n=65536 | 903,112 (0,48%) | 11,633 (1,96%) | 9,538 (1,59%) | 35,887 (2,88%) | 37,545 (0,23%) |
| elementwise-relu n=65536 | 717,031 (0,52%) | 8,349 (2,52%) | 6,324 (0,88%) | 5,996 (0,79%) | 20,134 (0,31%) |
| reduction-sum n=1,048,576 | 4,183,571 (1,05%) | 93,742 (0,12%) | 39,060 (0,64%) | 105,614 (0,30%) | 204,994 (1,01%) |
| matmul f32 64×64 | 245,985 (10,04%) | 8,433 (0,24%) | 5,815 (0,05%) | 15,653 (0,19%) | 44,515 (0,30%) |
| matmul f32 256×256 | 9,354,072 (1,61%) | 339,195 (0,16%) | 297,173 (0,09%) | 170,299 (0,40%) | 354,708 (0,45%) |
| mlp-forward batch=1* | 54,808 (4,76%) | 26,992 (0,68%) | 2,643 (0,12%) | 8,134 (0,16%) | 335,336 (0,30%) |

\* partially comparable, caveat pairing §2 berlaku sama. Tercepat per
workload sesi ini: Candle (add, reduction, matmul-64, mlp-forward), Burn
(relu, matmul-256). **Verdict W1 sesi ini: GoTorch Pure Go tidak menang
pada workload mana pun** (selisih terhadap tercepat ≈95× add, ≈120×
relu, ≈107× reduction, ≈42× matmul-64, ≈55× matmul-256, ≈21×
mlp-forward). Drift median PyTorch eager 1T terhadap artefak T37 adalah
−8,4% sampai +5,4% — dalam band CV terukur, jadi bukti tertahan dapat
direproduksi. Sampel Go matmul-64 ber-CV 10,04% masih di dalam band
materialitas ≤20%.

Strata 12T (detail lengkap di artefak): PyTorch matmul-256 eager 81,629
adalah baris 12T tercepat workload itu; Candle 12T add ber-CV 35,37%
sehingga **tidak verdict-bearing** menurut aturan materialitas;
Burn 12T matmul-256 (278,749) dilaporkan apa adanya lebih lambat dari
strata 1T-nya sendiri (170,299); TensorFlow 12T reduction eager 108,826
membaik dari 1T-nya (204,994). GoTorch tidak punya baris kernel 12T
terpisah, sama seperti T37.2.

### Compile/graph adalah strata terpisah, dengan biaya compile tercatat

- PyTorch `torch.compile` 1T: matmul-64 median 25,892 ns/op dengan
  `compile_time_s` 0,144; matmul-256 median 371,831 dengan 0,171 —
  keduanya lebih lambat dari eager sebelum biaya compile dihitung.
  Semua baris compile lain `failed` (Inductor membutuhkan MSVC `cl`
  yang tidak terpasang) dan dipertahankan di artefak, bukan dihapus.
- TensorFlow `tf.function` (graph) 1T: waktu tracing per workload
  tercatat sebagai `compile_time_s` (rentang 0,006–0,082s di run ini)
  dan median graph dilaporkan sebagai strata sendiri (mis. mlp-forward
  graph 167,993 vs eager 335,336; matmul-64 graph 143,776 vs eager
  44,515 — overhead dispatch mendominasi operasi kecil).

### W2 — training step terstandar sesi ini

| Framework | eager 1T | eager 12T | graph/compile 1T |
|---|---:|---:|---:|
| PyTorch | 204,791 (0,26%) | 204,331 (0,96%) | compile **failed** (MSVC `cl` tidak ada, dipertahankan) |
| TensorFlow | 2,286,347 (2,42%) | 2,250,001 (2,52%) | graph 190,958 (0,24%) |
| GoTorch | `BenchmarkMLPRecipeTrain` median 1,866,279 (CV 8,12%, rentang 1,578,917–2,048,420) — **workload berbeda, partially comparable, tidak dipakai untuk verdict** | — | — |
| Candle / Burn | **not run** (harness training tidak dibangun; alasan sama seperti T37.2 §5) | | |

Pada spesifikasi yang sama, TF eager ≈11,2× lebih lambat dari PyTorch
eager untuk step sekecil ini; TF graph ≈ setara PyTorch eager. Drift
terhadap T37 W2 dalam ±9%.

### W3 — Decoder SmolLM2-135M terpin, dieksekusi ulang sesi ini

Checkpoint, digest, prompt token-ID `[504 3575 282 4649 314]`, konversi
BF16→F32, dan gerbang correctness identik kedua sisi (token pertama
7042, logit dalam 0,05 dari 15.965490, greedy `[7042 30 7042 314]`)
sebelum timing dikutip; paritas token-ID tokenizer Go terhadap
`tokenizer.json` terpin kini juga **PASS tereksekusi** sesi ini
(`TestHuggingFaceByteLevelTokenizerPinnedParity`, 0,08s — sesi T43.2
awal hanya SKIP tanpa env).

| Metrik (median) | Go 1T | Go 12T | PyTorch 1T | PyTorch 12T |
|---|---:|---:|---:|---:|---:|
| Load checkpoint (dinding) | 5.934,4 ms | 5.516,6 ms | 164,3 ms | 214,5 ms |
| — fase Go: shard_reads / conversion / binding | 1.445,5 / 2.142,1 / 654,0 ms | 1.286,6 / 1.974,6 / 635,8 ms | (di dalam load) | (di dalam load) |
| TTFT (forward prompt pertama) | 2.522,8 ms | 2.367,9 ms | 81,8 ms | 71,2 ms |
| Langkah generate (full-forward) | 2.737,9 ms | 2.440,0 ms | 82,4 ms | 79,5 ms |
| Memori sesudah/saat load | heapAlloc 3.462.930.712 B (bukan RSS) | heapAlloc 2.365.873.112 B | RSS puncak saat load 1.901.015.040 B (Δ +1.543.356.416 B) | RSS puncak 1.910.992.896 B (Δ +1.552.293.888 B) |

Fase conversion Go (BF16→F32, ±2,0s) dipisah dari shard_reads dan
binding; load PyTorch termasuk konversi di dalamnya, sama seperti
T37.2. TTFT PyTorch ≈31× dan langkah generate ≈33× lebih cepat dari
GoTorch pada 1T di host/jalur sesi ini — kondisi terukur jalur HF eager
tape-per-forward full-recompute versus kernel vendor, bukan klaim
umum. Drift terhadap T37.2 W3 kecil (load Go +2…+10%, median PyTorch
dalam ±3%). Log timing Go tertahan di
`tools/gotorch-benchmark/inputs-t43/go-smollm2-timing-{1t,12t}.txt`;
artefak PyTorch di `results-smollm2-t43-{1t,12t}.json`. Throughput
generate setara dari median full-forward: ≈0,37 token/s Go 1T dan
≈12,1 token/s PyTorch 1T (turunan median, bukan pengukuran
streaming/KV tambahan).

### Fase dan kualitas pada run baru

- **Conversion/load:** tidak berlaku untuk W1/W2 in-memory; untuk W3
  diukur ulang sesi ini dengan fase Go terpisah (§7.1).
- **Compile:** strata dan `compile_time_s` di atas; kegagalan dipertahankan.
- **Prefill/decode:** hanya workload harness `decoder-forward-seq64`
  PyTorch (ekuivalensi shape-approximate berlabel di artefak): eager 1T
  median 7,018,472 ns/op, 12T 3,465,967 ns/op. Tidak ada klaim padanan Go
  untuk workload itu pada run ini (bukan bagian filter kolektor), dan
  prefill/decode decoder nyata tetap record W3 T37.2.
- **Steady-state:** median/CV tabel di atas (5 sampel; Go 200ms × 5).
- **Memory:** kolektor Go merekam `bytes_per_op` dan `peak-heap-bytes`
  per benchmark di `inputs-t43/results.json`; RSS eksternal tidak
  disampel pada run W1/W2 ini (limitasi yang sama seperti T37.2 §7.4,
  dinyatakan, bukan dibandingkan sebagai metrik yang sama).
- **Quality:** gate kebenaran harness (eksak terhadap referensi f64;
  decoder seq64 berlabel approximate) lulus sebelum timing untuk semua
  baris `ok`; baris `failed` tidak dijadikan angka.

### Artefak mentah run baru

- Go: `tools/gotorch-benchmark/inputs-t43/` (`results.json`,
  `benchmark.txt`, `summary.md`, `environment.txt`, `machine.json`,
  `phase-benchmarks.txt` (§5),
  `go-extra-{relu,reduction,matmul256}.txt`,
  `go-training-benchmarks.txt` — log teks berkode UTF-16 dari redireksi
  PowerShell; profil biner kolektor tidak dipertahankan).
- PyTorch: `tools/pytorch-benchmark/results-t43-1t.json`,
  `results-t43-12t.json`, `results-training-t43-{1t,12t}.json`,
  `results-smollm2-t43-1t.json`, `results-smollm2-t43-12t.json`.
- Go W3 timing logs: `tools/gotorch-benchmark/inputs-t43/go-smollm2-timing-{1t,12t}.txt`
  (UTF-16 dari redireksi PowerShell, pola yang sama seperti log ekstra).
- TensorFlow: `tools/tensorflow-benchmark/results-t43-{1t,12t}.json`.
- Candle: `tools/candle-benchmark/results-t43-{1t,12t}.json`.
- Burn: `tools/burn-benchmark/results-t43-{1t,12t}.json`.

Seluruhnya diverifikasi keberadaan/skema/strata thread-nya oleh
`TestT43RetainedBenchmarkArtifacts` yang diperbarui. Tidak ada ranking
global yang dinyatakan dari run baru ini; verdict tetap per-workload.

## 8. Batasan penerimaan

Record ini memenuhi T43.3 sebagai lapisan bukti: harness dan skema
TASK_12 dipakai ulang tanpa duplikasi, protokol pencocokan TASK_37
dikutip dengan strata dan limitasinya, fase conversion/load/compile/
prefill/decode/steady-state/memory/quality dinyatakan terpisah sesuai
ketersediaan bukti masing-masing, artefak mentah dan kegagalan
dipertahankan, dan tidak ada ranking global yang dinyatakan dari
cakupan workload/model yang sempit ini.
