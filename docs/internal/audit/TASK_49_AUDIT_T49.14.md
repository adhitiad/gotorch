# TASK_49 T49.14 — Reproducible Cross-Framework Qualification (Audit & Plan)

> **Status:** In Progress — audit read-only selesai; belum ada sesi pengukuran baru dalam cakupan T49.14. T49.14 adalah P1 dan tidak menunggu gate T48.5 untuk audit, tetapi Pass yang dipublikasikan tetap menuntut clean tree + sesi bersih.
> **Prioritas:** P1
> **Tanggal:** 2026-12-17
> **Aturan keras:** reuse kolektor TASK_12 + harness yang ada; dilarang membuat standar benchmark/format hasil kedua; jangan mengisi sel yang tidak sebanding dengan estimasi; jangan pernah mengedit angka historis.

## 1. Inventaris yang sudah ada (butir 1 — fondasi lengkap, tidak perlu harness baru)

| Komponen | Keadaan | Lokasi |
|---|---|---|
| Kolektor TASK_12 | `results.json` skema `gotorch-benchmark/1` (raw samples disimpan), `environment.txt` (git head/dirty, GOMAXPROCS, packages), `machine.json`, `summary.md`, profil per paket; workflow matrix native Windows/Linux AMD64/ARM64, cron mingguan + dispatch | `.github/scripts/collect-benchmarks.ps1`, `.github/workflows/benchmarks.yml` |
| Kebijakan regresi TASK_12 | `compare-benchmarks.ps1` mode JSON: wall time hard ≥+10% bila kedua CV ≤20%; CV 20–35% warning; CV >35% inconclusive; allocs/byte hard >+10%; exit 0/2/3; baseline hanya maju saat pass bersih | `.github/scripts/compare-benchmarks.ps1`, `TASK_12_AUDIT_T12.6.md` |
| PyTorch harness | torch 2.15.0+cpu, Python 3.14.5, skema `pytorch-benchmark/1`; W1 tensor suite eager/compile, W2 training step, W3 SmolLM2 inference + incremental | `tools/pytorch-benchmark/` |
| Candle harness | candle-core 0.11.1, release opt-3, skema `candle-benchmark/1`, strata 1T/12T | `tools/candle-benchmark/` |
| Burn harness | burn 0.19.0 feature `ndarray`, release opt-3, skema `burn-benchmark/1`, strata 1T/12T | `tools/burn-benchmark/` |
| TensorFlow harness | tensorflow 2.22.0, Python 3.14.5, skema `tensorflow-benchmark/1`; mode eager + graph (`tf.function`, `compile_time_s` terpisah); W2 spec-matched dengan PyTorch | `tools/tensorflow-benchmark/` |
| Protokol pembandingan | strata, status comparable/partially comparable/unsupported/not run, protokol adil §5 | `TASK_37_AUDIT_T37.0.md`, `COMPETITIVE_TARGETS.md` |
| Artefak mentah tertahan | T37.2 (dirty-tree interim), T43, T48 clean (`inputs-t48/`, `inputs-t48kv/`); belum ada seri baru untuk T49.14 | `tools/*/results-t*.json`, `tools/gotorch-benchmark/inputs-t48*/` |

Tidak ada komponen yang perlu dibuat ulang. T49.14 sepenuhnya soal **seri pengukuran baru yang bersih + artefak lingkungan lengkap + penyajian per-workload**, di atas harness yang ada.

## 2. Yang sudah terpenuhi vs belum

| Butir | Keadaan | Bukti / catatan |
|---|---|---|
| 1. Reuse TASK_12 + harness | **Terpenuhi** | kolektor, compare policy, empat harness eksternal + Go semua tertahan; `PERF_MATRIX_20261211.md` sudah digantikan artefak T37.2 |
| 2. Versi pinned, host sama, strata sebanding | **Sebagian** | versi pinned ada di JSON environment; host tercatat (Ryzen 5 5600G, 12 logical, Windows AMD64); strata 1T/12T, f32 kontigu, seed sama; tetapi thread mismatch (Q4), power scheme tak tercatat (Q5), mode optimasi tidak seragam tersedia (Q8) |
| 3. Catat kasus tak sebanding | **Sebagian** | T37.2 §5 mencatat per-workload `not run`/`excluded`/`partially comparable` dengan alasan; belum ada satu matriks T49.14 (Q7) |
| 4. Laporan median/CV/p50/p95/throughput/latency/allocation/memory + warm-up + ≥2 sesi bersih | **Belum** | median+CV+raw samples ada; p95/p50, throughput, allocation/memory eksternal, warm-up seragam, sesi bersih ganda belum (Q1–Q3) |
| 5. Preserve historis + seri additive baru | **Belum diformalkan** | artefak lama utuh; belum ada namespace/seri T49.14 dan prosedur penambahan (Q9) |
| 6. PyTorch eager referensi utama; Candle/Burn/TF lane sekunder | **Sebagian** | T48.5 membandingkan Go vs PyTorch eager per strata; tetapi tabel T37.2 menampilkan kolom "Tercepat sesi ini" lintas framework, bukan penyajian primer-vs-sekunder (Q6) |

## 3. Matriks cakupan komparabilitas dari artefak yang ada

| Workload | GoTorch | PyTorch | Candle | Burn | TensorFlow |
|---|---|---|---|---|---|
| W1 tensor suite (add, relu, sum, matmul-64/256, mlp) | terukur (T37.2 dirty; T48.5 clean Go↔PyTorch sebagian) | terukur, referensi utama | terukur T37.2 dirty | terukur T37.2 dirty | terukur T37.2 dirty |
| W2 training step | **partially comparable** (resep MLP penuh berbeda) | terukur spec-matched | **not run** | **not run** | terukur spec-matched (eager + graph) |
| W3 decoder SmolLM2 | terukur (heapAlloc, bukan RSS) | terukur (RSS puncak) | **not run** | **not run** | **not comparable** (tanpa jalur native) |
| W4 SFT decoder / W5 LoRA | terukur internal | **not run** | **not run** | **not run** | **not comparable** |
| W6 GGUF packed | terukur internal | **excluded** (tanpa kernel sepadan) | excluded | excluded | excluded |
| W7 eager vs compiled/graph | terukur internal (functional, tidak lebih cepat) | compile **gagal di host** (MSVC `cl` absen); matmul compile terukur | belum dibangun | belum dibangun | graph terukur (strata terpisah) |

Semua sel di atas sudah berada pada status 4 tingkat (comparable / partially comparable / unsupported / not run). Tidak ada sel yang diisi dengan estimasi.

## 4. Gap analysis

| # | Gap | Bukti | Penutup |
|---|---|---|---|
| Q1 | **Belum ada seri bersih multi-sesi T49.14 lintas framework** | T37.2 = satu host, dirty-tree interim (`c58eaf0`), bukan publishable; T48.5 clean tetapi hanya Go↔PyTorch dan verdict Pass menuntut ≥2 sesi bersih (mlp-forward masih "Pass candidate"; KV decode Partial, rerun belum) | Seri baru dua sesi bersih (host idle, tree bersih) untuk Go 1T (+4T bila relevan) vs PyTorch eager; lane sekunder menyusul di seri yang sama. Pass hanya bila ≥2 sesi bersih memenuhi gerbang |
| Q2 | **Field laporan tidak seragam** | semua harness: median + CV + 5 raw sample. `p50/p95` tidak dihitung di mana pun; `throughput` tidak jadi field (hanya diturunkan di prosa, mis. token/s); alloc/byte/peak-heap hanya di `gotorch-benchmark/1`; harness eksternal tak punya field allocation/memory; memori W3 Go = `heapAlloc` vs PyTorch RSS (dinyatakan tak sebanding) | Laporkan median + CV + p50/p95 dari raw sample yang sudah tersimpan (tanpa harness baru), throughput/latency sebagai turunan berlabel, dan memory dengan metrik yang dinyatakan per framework (RSS vs heapAlloc tidak pernah dibandingkan langsung) |
| Q3 | **Definisi pengukuran drift antar harness** | CV: PyTorch `pstdev/mean`; TF `pstdev/median`; Candle/Burn `pstdev/median`; PyTorch harness tidak punya warm-up untimed eksplisit (kalibrasi yang berfungsi sebagai pemanasan ikut dihitung), TF/Candle/Burn punya | Tetapkan satu definisi pelaporan CV (sebutkan pembaginya per harness di tabel) dan aturan warm-up minimal yang sama; jangan ubah angka lama — normalisasi hanya di seri baru |
| Q4 | **Thread strata tidak seragam di tabel W1 T37.2** | Go berjalan pada `GOMAXPROCS` default runtime (12) sementara kolom eksternal 1T memakai 1 thread; T48.5 mem-pin `GOMAXPROCS=1` untuk 1T; PyTorch `interop_threads=6` | Seri T49.14 harus pairing strata eksplisit: Go 1T vs eksternal 1T (dan 4T vs 4T); sel yang beda strata ditandai partially comparable, bukan dibandingkan diam-diam |
| Q5 | **Environment tidak lengkap per artefak eksternal** | JSON PyTorch/Candle/Burn/TF memuat versi, OS, machine, thread; tidak memuat git head/dirty, model CPU, power policy, command/hash artefak. T37.2 menyatakan power scheme tidak tercatat; Go collector punya `git_head`/`git_dirty`/`machine.json` | Manifes lingkungan per seri (git head + dirty, CPU, power scheme, perintah persis, hash artefak) sebagai artefak baru aditif; JSON lama tidak diedit |
| Q6 | **Penyajian primer-vs-sekunder belum diterapkan** | Requirement: PyTorch eager = referensi utama; Candle/Burn/TF lane sekunder, bukan target ranking. Tabel T37.2 §2 punya kolom "Tercepat sesi ini" lintas lima framework | Tabel verdict T49.14 selalu Go-vs-PyTorch-eager per strata; lane sekunder disajikan terpisah tanpa kolom agregat/peringkat; jangan menyimpulkan superioritas dari subset |
| Q7 | **Cakupan komparabel belum diputuskan** | W4/W5 eksternal belum dibangun; Candle/Burn W3 belum; TF W3/W4 excluded; W2 Go belum punya benchmark inisialisasi-identik | Masukkan semuanya ke matriks T49.14 dengan status + alasan; keputusan bangun vs defer eksplisit — dilarang mengisi dengan angka proksi |
| Q8 | **Lane mode optimasi tidak seragam** | PyTorch `torch.compile` gagal di host (MSVC), TF graph terukur, Candle/Burn compiled belum dibangun, Go compiled (nncompile) fungsional tetapi belum lebih cepat | Setiap mode adalah strata terpisah (eager / graph / compiled); sel yang gagal dicatat `failed` + alasan; tidak pernah mencampur eager dan compiled dalam satu verdict |
| Q9 | **Prosedur seri aditif belum diformalkan** | Artefak T37/T43/T48 tertahan utuh, tetapi belum ada lokasi/nama seri T49.14 atau aturan penulisan | Direktori artefak seri baru (mis. `tools/gotorch-benchmark/inputs-t49...`) + dokumen audit T49.14 baru; `PERFORMANCE_BASELINES.md` hanya ditambah bagian baru; angka lama tidak disentuh |

## 5. Rencana bertahap

1. **Tahap 1 — kunci protokol (dokumen saja, tanpa host run):** matriks komparabilitas tunggal (§3) + aturan penyajian primer/sekunder (Q6) + definisi field (Q2/Q3: CV, p50/p95, warm-up, metrik memori) + aturan verdict memakai ambang TASK_12/T48.5 tanpa perubahan (Go best supported ≤ PyTorch eager, CV ≤20% kedua sisi, ≥2 sesi bersih; else Partial/Blocked dengan faktor terukur).
2. **Tahap 2 — seri baru aditif (hanya pada tree bersih + host idle):** dua sesi bersih Go 1T (+4T) vs PyTorch eager 1T/4T dengan perintah README yang ada; lanjut lane sekunder Candle/Burn/TF pada strata yang sama; tulis manifes lingkungan lengkap (Q5); semua output ke namespace seri baru (Q9).
3. **Tahap 3 — publikasi aditif:** verdict Pass/Partial/Blocked per workload/strata di dokumen audit + bagian baru `PERFORMANCE_BASELINES.md`; kasus not run/not comparable tetap tercantum; tanpa leaderboard agregat.

## 5b. Sesi bersih 1 (2026-12-18) — Go 1T vs PyTorch eager 1T

**Artefak:** `tools/gotorch-benchmark/inputs-t49.14-20261218/` (`pytorch-eager-1t.json`, `go-1t.txt`, `environment.json`). Host: Ryzen 5 5600G, Windows AMD64, GOMAXPROCS=1, torch 2.15.0+cpu threads=1, 5 sampel. Go dijalankan **Pure Go** (OpenBLAS tidak tersedia) sehingga bukan "best supported backend" untuk matmul. Tree: hanya direktori artefak yang untracked (tanpa perubahan source).

| Workload | Go median (1T) | PyTorch eager median (1T) | Rasio | CV kedua sisi ≤20% | Verdict |
|---|---:|---:|---:|---|---|
| elementwise-add n=65536 | 115.101 ns | 12.052 ns | ~9,55× di belakang | ya | **Partial** |
| elementwise-relu n=65536 | 225.546 ns | 8.049 ns | ~28,0× di belakang | ya | **Partial** |
| reduction-sum n=1048576 | 758.916 ns | 94.437 ns | ~8,04× di belakang | ya | **Partial** |
| matmul-64 | 159.984 ns | 8.311 ns | ~19,3× di belakang | ya | **Partial** |
| matmul-256 (Pure Go) | 8.556.193 ns | 344.337 ns | ~24,9× di belakang | ya | **Partial** (OpenBLAS tidak tersedia; T48.5 dengan OpenBLAS Pass) |
| mlp-forward batch=1 | 15.716 ns | 25.555 ns | **0,62× (Go lebih cepat)** | ya | **Pass candidate** (butuh sesi bersih kedua) |
| decoder-forward seq64 | tidak dijalankan sesi ini | 6.839.720 ns | — | — | **not run** |

**Sesi bersih 2 (2026-12-18):** perintah identik, artefak `pytorch-eager-1t-s2.json` dan `go-1t-s2.txt`. Median, CV, p50 (=median, n=5), dan p95 (nearest-rank) kedua sesi:

| Workload | Sesi | Go median / p95 / CV | PyTorch median / p95 / CV | Rasio | Verdict |
|---|---|---:|---:|---:|---|
| add | 1 | 115.101 / 115.565 / 0,2% | 12.052 / 12.103 / 0,4% | 9,55× | Partial |
| add | 2 | 117.372 / 119.762 / 1,2% | 11.328 / 15.257 / 12,8% | 10,36× | Partial |
| relu | 1 | 225.546 / 238.218 / 2,6% | 8.049 / 8.306 / 1,7% | 28,02× | Partial |
| relu | 2 | 223.651 / 224.279 / 0,5% | 8.529 / 9.936 / 8,3% | 26,22× | Partial |
| sum | 1 | 758.916 / 767.756 / 0,5% | 94.437 / 99.150 / 2,1% | 8,04× | Partial |
| sum | 2 | 785.075 / 811.506 / 2,4% | 94.950 / 96.024 / 0,8% | 8,27× | Partial |
| matmul-64 | 1 | 159.984 / 160.976 / 0,4% | 8.310 / 8.377 / 0,5% | 19,25× | Partial |
| matmul-64 | 2 | 175.968 / 215.934 / 11,2% | 8.445 / 8.630 / 1,0% | 20,84× | Partial |
| matmul-256 (Pure Go) | 1 | 8.556.193 / 8.569.137 / 0,1% | 344.337 / 348.888 / 1,3% | 24,85× | Partial |
| matmul-256 (Pure Go) | 2 | 8.787.452 / 8.909.989 / 1,2% | 340.597 / 347.848 / 1,2% | 25,80× | Partial |
| **mlp-forward batch=1** | 1 | 15.716 / 17.204 / 3,9% | 25.555 / 25.586 / 0,1% | **0,61×** | **PASS** |
| **mlp-forward batch=1** | 2 | 17.096 / 17.351 / 0,9% | 25.410 / 26.481 / 1,7% | **0,67×** | **PASS** |

- Warm-up: PyTorch harness 10 iterasi warm-up untimed; Go benchmark harness melakukan pemanasan implisit sebelum penjadwalan sampel.
- Throughput/latency: Go melaporkan elem/s dan mlp-iterations/s; harness PyTorch tidak punya field throughput, jadi tidak diturunkan diam-diam (latency ns/op adalah angka primer).
- Memori/alokasi: Go melaporkan B/op, allocs/op, peak-heap-bytes; PyTorch tidak melaporkan metrik alokasi → **tidak dibandingkan**.
- Verdict: **mlp-forward Pass** (Go ≤ PyTorch di dua sesi bersih, CV ≤20% kedua sisi). Workload lain Partial dengan faktor terukur; matmul-256 tetap Partial karena backend Pure Go (OpenBLAS tidak tersedia di host) meski T48.5 dengan OpenBLAS pernah Pass.
- decoder-forward-seq64: Go not run (lihat `comparability.json`); tidak diisi estimasi.

## 6. Acceptance checklist (tetap terbuka)

- [ ] Setiap perbandingan yang dipublikasikan memuat environment persis + perintah/artefak reproducible — belum lengkap (Q5/Q9).
- [ ] Pass/Partial/Blocked diputuskan per workload dengan ambang TASK_12 yang tidak diubah — aturan ada, seri bersih multi-sesi belum (Q1/Q8).
- [ ] Tanpa leaderboard global/klaim superioritas kompetitor dari subset kecil — aturan ditegakkan lewat layout tabel (Q6).
- [ ] Kasus tidak sebanding dicatat, bukan diisi estimasi — praktik ada di T37.2; matriks tunggal T49.14 belum (Q7).
- [ ] Reuse TASK_12 + harness yang ada, tanpa standar benchmark kedua — terpenuhi (§1).

---
*T49.14 status: [x] Audit reuse kolektor/harness · [x] Audit field & strata · [x] Matriks komparabilitas · [x] Gap analysis Q1–Q9 · [x] Protokol T49.14 terkunci (Tahap 1: `TASK_49_PROTOCOL_T49.14.md`) · [ ] Seri bersih ≥2 sesi (Tahap 2) · [ ] Publikasi aditif (Tahap 3) · [ ] Acceptance terpenuhi*
