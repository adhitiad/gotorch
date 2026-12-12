# Audit TASK_41 T41.5 — Performance, Security, and Compatibility Evidence

> **Status:** T41.5 selesai 2026-12-12. Fuzz terbatas bersih, benchmark
> decode/load/validasi/matmul terekam dengan metode dan caveat penuh,
> kualitas model diringkaskan dari pengukuran T41.2–T41.4, dan matriks
> kompatibilitas format × arsitektur × dtype × backend diterbitkan di
> MODEL_INTEROP dari kombinasi terverifikasi saja. Perbandingan waktu
> jalan terhadap runtime eksternal **tidak dilakukan** (tidak ada
> transformers/auto_gptq/awq/ExLlama di environment; venv converter hanya
> membawa torch polos) dan tidak diklaim di mana pun.
> **Kanonik:** TASK.md: tidak ada ID Pxx untuk T41 / TASK_41.md: T41.5 /
> Off-task: tidak ada.

## 1. Fuzz dan suite regresi keamanan

Target fuzz baru (semua terbatas, ukuran input kecil, kontrak "tidak pernah
panic; sukses berarti output berbentuk benar dan finite"):

| Target | Permukaan | Durasi sesi | Hasil |
|---|---|---|---|
| `FuzzDequantizeGPTQAWQEXL2` (`src/quantization`) | Ketiga decoder dengan tensor kecil acak-terbatas termasuk varian invalid (packing AWQ acak, g_idx di luar rentang, bits EXL2=7, invperm duplikat) | 25 dtk, 969.934 eksekusi | PASS, tanpa temuan |
| `FuzzParseHuggingFaceQuantizationConfig` (`src/interop`) | Parser `quantization_config` + ekstraksi mentah dari config utuh | 20 dtk | PASS |
| `FuzzQuantizedMetadataJSONValidate` | Unmarshal JSON metadata GPTQ/AWQ/EXL2 lalu `Validate()` | 15 dtk | PASS |
| `FuzzValidateQuantizedTensorSets` | Validasi tensor-set T41.1 + derivasi EXL2 terhadap metadata/tensor acak | 20 dtk | PASS |

Regresi keamanan tambahan yang selalu-jalan:
`TestBuildQuantizedRejectsInvalidCheckpointLayouts` (config dense tanpa
kuantisasi, berkas bobot ambigu, checkpoint sharded, berkas hilang,
metode tak dikenal — semua ditolak sebelum model diterbitkan),
penolakan kedalaman JSON berlebihan (>40 tingkat) pada ekstraksi dan
parser `quantization_config`, serta seluruh tabel penolakan T41.1/T41.2
yang sudah ada (bits/packing asing, bentuk/dtype salah, qzeros
non-konstan untuk simetris, g_idx non-sekuensial, invperm duplikat,
overflow dimensi dan jumlah grup).

## 2. Benchmark (metode penuh)

Host: Windows AMD64, AMD Ryzen 5 5600G (6 core / 12 thread; nama benchmark
berakhiran `-12`), Go `go1.27.4 windows/amd64`, CGO default sesi, working
tree kotor (pekerjaan lain belum ter-commit) — angka adalah pengukuran
lokal sesi, **bukan baseline bersih TASK_28** dan tidak boleh dibandingkan
lintas host/sesi tanpa metode yang sama. `peak-heap-bytes` adalah sampling
heap proses global per helper TASK_12 yang ada (bukan atribusi per-operasi);
`B/op` dan `allocs/op` dari `-benchmem` adalah alokasi per operasi termasuk
tensor hasil. Perintah: `go test -run=NONE -bench=<nama> -benchtime=1s -benchmem`
per paket.

| Benchmark | Bentuk | ns/op | Throughput output | B/op | allocs/op |
|---|---|---|---|---|---|
| `BenchmarkDequantizeGPTQ896` | GPTQ 896×896 bits4 g128 output-packed | 8.669.209 | 370 MB/s | 10.916.457 | 46 |
| `BenchmarkDequantizeGPTQGate4864` | GPTQ 4864×896 | 47.983.444 | 363 MB/s | 59.251.565 | 46 |
| `BenchmarkDequantizeAWQ896` | AWQ GEMM 896×896 bits4 | 7.014.524 | 458 MB/s | 10.916.472 | 46 |
| `BenchmarkDequantizeEXL2896` | EXL2 896×896 7×128 @5bit | 6.214.227 | 517 MB/s | 11.189.657 | 63 |
| `BenchmarkParsePinnedQuantizationConfigs` | Parse 3 config terpin | 35.015 | 11,9 MB/s input | 25.453 | 376 |
| `BenchmarkValidateQuantizedTensorSets` | Validasi tensor-set GPTQ gate | 108.768 | — | 68.424 | 33 |
| `BenchmarkLoadQuantizedSafetensorsSynthetic` | Baca file SafeTensors ~0,4 MB + satu tensor | 3.556.538 | 113 MB/s | 3.371.952 | 102 |
| `BenchmarkQuantizedGPTQDecodeLinearForward` | nn.Linear hasil dekode GPTQ 896×896, 1 token | 7.130.507 | 450 MB/s | 25.802.442 | 158 |

Pembacaan jujur: dekuantisasi Pure Go berjalan 320–550 MB/s output F32
pada host ini dan bukan bottleneck assembly; waktu test assembly nyata
±170 dtk per format di sesi T41.4 didominasi jalur load/bind builder
dense (salinan dan konversi per tensor) serta forward CPU reference
model penuh — keduanya ranah optimasi TASK_28/TASK_12 lanjutan, bukan
diperbaiki diam-diam di T41.5. Tidak ada klaim kinerja lintas
format/runtime yang dibuat dari angka-angka ini.

## 3. Kualitas model (dari pengukuran T41.2–T41.4, diringkas)

| Format | Paritas bobot vs base BF16 terpin (sampel) | Paritas forward vs base terakit |
|---|---|---|
| GPTQ-Int4 (output-packed qzeros) | corr 0.985–0.991, relL2 0.13–0.17 (3 Linear) | argmax sama, corr logit 0.971 |
| AWQ GEMM (folded channel-scale) | corr 0.968–0.995, relL2 0.10–0.26 (folded) | argmax sama, corr logit 0.974 |
| EXL2 (derivasi q_groups) | corr 0.995–0.999, relL2 0.03–0.10 (4 sampel incl. lm_head) | argmax sama, corr logit 0.976 |

Detail dan metode ada di audit T41.2–T41.4 §§2–6. Tidak ada pengukuran
kualitas tugas (benchmark downstream) yang dilakukan; klaim kualitas
dibatasi pada paritas bobot dan logit tersebut.

## 4. Perbandingan runtime referensi

Perbandingan numerik terhadap referensi terpin (bobot BF16 model dasar
yang sama dan forward model dasar terakit) adalah bukti T41.2–T41.4 di
atas. Perbandingan **waktu jalan** terhadap runtime inferensi eksternal
(transformers/ExLlama/llama.cpp) tidak dilakukan: tidak satu pun tersedia
di environment sesi ini (diperiksa: venv converter hanya membawa torch
polos, tanpa transformers/auto_gptq/awq; memasang dependensi baru adalah
keputusan foster/supply-chain tersendiri, bukan pekerjaan T41.5). Kolom
runtime pada matriks karena itu hanya mencantumkan backend yang benar-benar
dijalankan.

## 5. Matriks kompatibilitas (terverifikasi saja)

Diterbitkan di `docs/public/guides/MODEL_INTEROP.md` bagian
"Quantized checkpoint interoperability (TASK_41)". Isinya persis tiga
kombinasi terpin T41.4 (GPTQ/AWQ/EXL2 × qwen2 Qwen2.5-0.5B × SafeTensors
I32/F16 terpaket × Pure Go CPU dequantized-F32) dengan level
readable/decode/assembled/executable terpisah dan varian di luar subset
tercantum sebagai ditolak. Tidak ada baris untuk arsitektur, backend,
atau varian producer lain.

## 6. Bukti verifikasi T41.5

- Fuzz: 4 target di §1 PASS pada durasi tercatat (25/20/15/20 dtk;
  eksekusi decoder 969.934). Corpus fuzz baru masuk cache GOCACHE sesi,
  bukan repo; seed regresi tetap ada sebagai seed corpus di file test.
- Benchmark perintah dan angka di §2 (sesi ini, dua run terekam:
  `-benchtime=3x` sanity lalu `-benchtime=1s` untuk angka audit).
- `go test ./src/interop/ ./src/quantization/ -count=1` PASS tanpa env
  fixture; race subset T41 PASS; `go vet` dan `gofmt -l` bersih;
  `go build ./...` PASS; cross-build `CGO_ENABLED=0` linux/amd64+arm64
  untuk paket terkait PASS pada sesi T41.2–T41.4 (tidak ada perubahan
  kode produksi sesudahnya selain test/benchmark/fuzz file).
- `validate-docs.ps1`: tidak ada error terkait TASK_41/MODEL_INTEROP.
