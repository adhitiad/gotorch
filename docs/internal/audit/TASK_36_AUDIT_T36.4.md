# Audit TASK_36 T36.4 — End-to-End Performance, Portability, and Documentation Closure

> **Status:** T36.4 selesai 2026-12-11; dengan itu TASK_36 selesai
> (T36.0–T36.4). Q6_K terbukti end-to-end pada checkpoint nyata terpin:
> token identik antara jalur packed dan jalur dekuantisasi referensi,
> dan output greedy packed adalah awalan persis dari runtime referensi
> independen Ollama/llama.cpp pada 4/4 prompt terdefinisi. Angka
> performa di bawah adalah pengukuran lokal **dirty-tree** (HEAD
> `c58eaf0` + perubahan TASK_36 yang belum ter-commit) — interim yang
> jujur, bukan baseline bersih TASK_28 dan bukan jadwal rilis.
> **Kanonik:** TASK.md: tidak ada ID Pxx untuk T36 / TASK_36.md: T36.4 /
> Off-task: tidak ada. Audit pendahulu: `TASK_36_AUDIT_T36.0.md`–`T36.3.md`.

## 1. Metode (butir 1–4)

Tidak ada harness benchmark baru. Pengukuran memakai jalur yang sudah
dibangun TASK_30/TASK_28:

- **End-to-end**: tes env-gated baru `TestGGUFRealQ6KPerfEvidence`
  (`src/inference/gguf_q6k_perf_test.go`), mengikuti pola
  `TestT30RuntimePerfEvidence` persis: fase parse/load dibatasi waktu
  dinding + span tracer, TTFT dan latensi antar-token dari callback
  `GenerateStreamIDs`, ringkasan stage (`load`/`prefill`/`decode`)
  dari `observability.SummarizeSpans`, RSS tersampel dari
  `sampleProcessMemory()` yang sudah ada (sampling 50 ms selama
  parse+load+generate untuk puncak tersampel).
- **Satu mode per proses** (`GOTORCH_T36_Q6K_MODE=packed|dense`) agar
  packed dan dense tidak saling mengotori memori; prompt, token baru
  (8, greedy `defaultSampling`), dan backend settings identik:
  token prompt `[785 6722 315 9625 374]` ("The capital of France is",
  5 token), dtype F32, tanpa build tags. Satu run warmup per mode;
  pengukuran: packed 3 run, dense 1 run (biaya; lihat §3).
- **Kernel terisolasi**: fungsi benchmark eksisting
  `BenchmarkPackedMatVecQ6K`/`BenchmarkPackedMatVecQ4_0` dengan
  pengaturan kolektor TASK_28 T28.0 (`GOAMD64=v1 CGO_ENABLED=0`,
  200 ms × 5 sampel). Kolektor penuh tidak dijalankan ulang karena
  cakupannya tidak berubah selain dua benchmark packed ini; angka
  TASK_28 yang sudah terpublikasi tidak disentuh.
- **Golden independen**: Ollama 0.40.15 lokal (llama-server/llama.cpp)
  dijalankan dari file yang sama persis (blob SHA-256 `2f822336…`),
  API generate `raw=true`, `temperature=0`, `seed=42`, `num_predict=12`.
  Model referensi dibuat di store Ollama lokal, dipakai, lalu dihapus
  dan server dihentikan; tidak ada artefak yang tertinggal.

Lingkungan: Windows AMD64 (build OS tercatat `10.0.28000` pada kolektor
TASK_28 di host yang sama), AMD Ryzen 5 5600G, 12 prosesor logis,
RAM total 15,3 GB, Go `go1.27.4 windows/amd64`, `GOMAXPROCS=12`.
Power scheme tidak di-query pada sesi ini (kesenjangan dicatat; angka
adalah observasi satu-sesi, bukan baseline penerbitan).

## 2. Hasil end-to-end: packed vs dekuantisasi (butir 1–2)

Checkpoint: `qwen2.5-0.5b-instruct-q6_k.gguf`
(`Qwen/Qwen2.5-0.5B-Instruct-GGUF` @
`9217f5db79a29953eb74d5343926648285ec7e67`, Apache-2.0, 650.379.104 B,
SHA-256 terverifikasi di kedua run).

| Fase | Packed | Dense (referensi dekuantisasi) | Rasio terukur |
| --- | ---: | ---: | ---: |
| Parse | 2.435 ms | 2.396 ms | ~sama |
| Load/bind | **2.586 ms** | 118.384 ms | 45,8× |
| TTFT (callback; median packed n=3, dense n=1) | 1.537 ms | 66.491 ms | 43,3× |
| Prefill (tracer avg) | 1.579 ms | 90.294 ms | 57,2× |
| Decode (callback mean inter-token) | 526,6 ms/token (**1,90 tok/s**) | 75.324 ms/token (0,013 tok/s) | 143× |
| Total request 8 token (median; dense n=1) | 5.270 ms | 593.762 ms | 112,7× |
| RSS tersampel puncak (50 ms) | 5,72 GB | 12,56 GB | — |
| Close | 11 ms | 9.608 ms | — |

Kebenaran keluaran mendahului kecepatan (kebijakan TASK_28):

- Kedua mode menghasilkan **token yang identik**:
  `[12095 13 1084 374 279 7772 3283 304]`
  (" Paris. It is the largest city in"), dan setiap run packed
  berurutan menghasilkan urutan yang sama (deterministik).
- Kualitas packed pada 4 prompt terdefinisi (_contains_):
  Paris ✓, oxygen ✓ (" oxygen. The ratio of hydrogen to oxygen"),
  `2 + 2 =` → " 4\n\\]\n\nTherefore, the" ✓ mengandung 4,
  presiden pertama → " George Washington. He was born on April" ✓.
- **Paritas runtime independen (Ollama/llama.cpp, greedy, raw)**:
  output GoTorch packed (8 token) adalah **awalan persis** dari
  output referensi 12 token pada 4/4 prompt:
  " Paris. It is the largest city in…" ⊂ "…Europe and the second";
  " oxygen. The ratio of hydrogen to oxygen…" ⊂ "…in water is";
  " 4\n\\]\n\nTherefore, the…" ⊂ "…value of \(a";
  " George Washington. He was born on April…" ⊂ "…April 16,".
  Dengan kriteria deklaratif gaya TASK_30 (kesepakatan token pertama
  ≥3/4), hasilnya **4/4** — lebih kuat dari sekadar token pertama:
  seluruh token yang dihasilkan GoTorch pada run ini identik-awalan.
  Waktu eval llama.cpp pada host yang sama tercatat ~19–22 ms/token
  (backend Haswell, 6 thread) — itu **konteks kompetitif untuk
  TASK_37**, bukan klaim yang dibuat tahap ini; celah GoTorch↔llama.cpp
  end-to-end tetap besar dan didominasi mesin transformer/tape di atas
  kernel, yang terlihat juga dari kernel terisolasi di §3.

Caveat satu-run dense: dense hanya punya satu run terukur (+ warmup
yang juga penuh) karena biayanya; angka dense adalah observasi
se-resolusi itu, bukan median. Puncak RSS tersampel dense 12,56 GB
pada RAM 15,3 GB berarti pengukuran dense mungkin ikut tekanan
memori/GC — rasio di atas dibaca dengan caveat itu. `HeapAlloc`
snapshot pada run performa dibaca tanpa GC paksa sesudahnya sehingga
delta-nya **tidak** dipakai sebagai heap hidup (heap hidup packed
ter-GC adalah angka T36.3: 898 MB sesudah load; churning kumulatif
load packed ~10,3 GB dan dense jauh lebih besar tercatat di log sesi).

## 3. Kernel terisolasi vs end-to-end (butir 1, kriteria keluar)

Medan terpisah, tidak dicampur:

- **Kernel** (`GOAMD64=v1 CGO_ENABLED=0`, 200 ms × 5, median):
  `BenchmarkPackedMatVecQ6K` bentuk `ffn_down` nyata (in 4864, out 896)
  **1.686.639 ns/op, 5.576 B/op, 22 allocs/op** (~2.120 MB/s);
  kontrol tak berubah `BenchmarkPackedMatVecQ4_0` (in 896, out 1024)
  373.764 ns/op, 5.584 B/op, 22 allocs/op. Kernel packed adalah
  bagian kecil dari biaya end-to-end GoTorch: decode packed
  526 ms/token didominasi sisa mesin transformer, bukan
  `PackedMatVec` (28 panggilan `ffn_down` semacam itu per token
  decode menyumbang orde puluhan ms). Rasio kernel-vs-dense di §2
  karenanya **bukan** atribusi ke kernel semata.
- **End-to-end**: §2. Alokasi generator per request yang tinggi pada
  T36.3 (kedua mode) tetap terbuka sebagai temuan profil: pada run
  sesi ini churn kumulatif juga besar di kedua mode; penyebabnya
  (mesin tape/transformer + materialisasi berulang) bukan kernel Q6_K
  dan profilasinya adalah pekerjaan lanjutan di luar T36.4, dicatat
  di bukan disembunyikan.

## 4. Portabilitas (butir 5)

| Platform | Yang dijalankan pada tahap ini | Hasil |
| --- | --- | --- |
| Windows AMD64 (native, host ini) | Tes Q6_K + suite terkait (`interop`, `compute`, `inference`, `nn`), benchmark §2–§3, `go build ./...` | PASS (perintah §6) |
| Linux AMD64 (WSL2 Ubuntu, host fisik sama, x86_64) | Biner tes `linux/amd64` CGO=0 hasil cross-compile, dijalankan di WSL: compute 7 tes Q6_K, interop 5, inference 11 | PASS semua. Ini bukti fungsional Linux; bukan bukti benchmark (kontensi hypervisor, sesuai catatan TASK_30) |
| Linux ARM64 | Cross-build `GOOS=linux GOARCH=arm64 go build ./...` saja | Build PASS. **Tidak ada eksekusi native** di lingkungan ini (tidak ada perangkat keras ARM64; qemu bukan bukti komparatif menurut kebijakan repo/P24-008). Jalur Q6_K adalah Pure Go portabel tanpa kode khusus-arsitektur (tanpa SIMD/assembly), jadi risiko platform terendah, tetapi bukti native-nya tetap milik matriks CI (`ubuntu-24.04-arm`) saat perubahan ini ter-push — tidak ada push pada sesi ini sesuai kebijakan repo |

Batas yang dinyatakan eksplisit: klaim platform T36.4 =
"terverifikasi native Windows AMD64, terverifikasi fungsional Linux
AMD64 via WSL2, ter-compile Linux ARM64" — bukan "terkualifikasi
benchmark di ketiga platform".

## 5. Dokumentasi yang diperbarui (butir 6)

- `PERFORMANCE_BASELINES.md`: seksi baru TASK_36 dengan tabel §2–§3,
  perintah mentah, dan label dirty-tree/interim yang tidak memajukan
  baseline bersih TASK_28.
- `MODEL_INTEROP.md`: ringkasan terukur Q6_K pada paragraf packed
  (angka + caveat + tautan), kalimat registry/packed sudah diperbarui
  bertahap pada T36.1/T36.2.
- `KNOWN_LIMITATIONS.md` dan `MEMORY_MODEL.md`: dua kalimat usang
  "wiring packed masih tertunda" (dicatat sejak audit T36.0 §4)
  diganti pernyataan opt-in yang benar untuk semua tipe packed
  termasuk Q6_K.
- Manifest (`gguf_compat.go`): catatan pending T36.2 sudah dihapus di
  T36.2; level Q6_K tetap executable tanpa parity_verified (paritas
  eksternal §2 dicatat di audit/dokumen, bukan dinaikkan levelnya
  diam-diam — manifest menyatakan evidence bersama untuk semua entri
  GGUF dan tidak diubah strukturnya pada tahap ini).

## 6. Perintah mentah sesi ini

```bash
# Packed dan dense end-to-end (proses terpisah).
GOTORCH_T36_Q6K_PATH=<qwen2.5-0.5b-instruct-q6_k.gguf> GOTORCH_T36_Q6K_MODE=packed go test ./src/inference -run TestGGUFRealQ6KPerfEvidence -v -count=1 -timeout 30m
GOTORCH_T36_Q6K_PATH=<qwen2.5-0.5b-instruct-q6_k.gguf> GOTORCH_T36_Q6K_MODE=dense  go test ./src/inference -run TestGGUFRealQ6KPerfEvidence -v -count=1 -timeout 30m
# Kernel (pengaturan kolektor TASK_28).
GOAMD64=v1 CGO_ENABLED=0 go test ./src/compute -run=NONE -bench "BenchmarkPackedMatVecQ4_0|BenchmarkPackedMatVecQ6K" -benchtime=200ms -count=5 -benchmem
# Linux AMD64 via WSL2: biner hasil CGO_ENABLED=0 GOOS=linux GOARCH=amd64 go test -c per paket,
# lalu dijalankan di Ubuntu WSL2 atas /mnt/c/... (compute/interop/inference, -run Q6K).
# Cross-build ketiga platform.
CGO_ENABLED=0 GOOS=linux GOARCH=amd64 go build ./...
CGO_ENABLED=0 GOOS=linux GOARCH=arm64 go build ./...
CGO_ENABLED=0 GOOS=windows GOARCH=amd64 go build ./...
```

## 7. Pemetaan kriteria keluar TASK_36 (§5)

- Baseline packed lama tertelusur tanpa duplikasi TASK_28/TASK_30 — T36.0.
- Tepat satu tipe K terpilih (Q6_K) terdekode dan dikonsumsi jalur
  model terintegrasi — T36.1 (referensi) + T36.2 (packed) +
  smoke/packed-binding 24/24 pada checkpoint nyata.
- Konformance numerik, fuzz/security, akuntansi memori, lifecycle,
  fallback — T36.3.
- Benchmark memisahkan kernel-terisolasi vs end-to-end dan
  membandingkan packed vs referensi dekuantisasi — §2–§3 dokumen ini.

Sisa terbuka yang **bukan** bagian TASK_36: profil/lanjutan alokasi
generator (T36.3 §4.2 → kandidat pekerjaan performa sesudahnya),
benchmark native Linux ARM64 (matriks CI saat push), dan perbandingan
kompetitif vs llama.cpp (TASK_37). Tidak ada rilis atau perubahan
metadata versi yang dilakukan pada tahap ini.
