# Laporan Kesiapan Rilis Lintas Platform — T25.8

> **Tanggal review:** 9 Desember 2026
> **Keadaan yang dinilai:** `main` pada `51d1c6f` (setelah T25.4.0–T25.4.7 dan T25.5–T25.7), dengan candidate `v0.2.7-rc.1` dan stable terakhir `v0.2.6` sebagai bukti rilis berjalan.
> **Checklist kanonis:** [TASK_25.md](../internal/planning/TASK_25.md) bagian T25.8.
> **Dokumen induk:** [VERSIONING.md](VERSIONING.md), [RELEASE_VALIDATION.md](RELEASE_VALIDATION.md), [TAG_SIGNING.md](TAG_SIGNING.md), [SUPPLY_CHAIN_SECURITY.md](SUPPLY_CHAIN_SECURITY.md), [CANDIDATE_RELEASE_REPORT.md](CANDIDATE_RELEASE_REPORT.md), [PLATFORM_COMPATIBILITY.md](PLATFORM_COMPATIBILITY.md), [BATCHED_MATMUL.md](../backend/BATCHED_MATMUL.md), [RUST_WORKER.md](../backend/RUST_WORKER.md), [ONNX_EXECUTOR_LIFECYCLE.md](../runtime/ONNX_EXECUTOR_LIFECYCLE.md).

Dokumen ini adalah review kesiapan akhir: ia tidak menjalankan ulang CI secara membabi buta, melainkan memeriksa apakah seluruh bukti dari T25.0 sampai T25.7 — ditambah pemeriksaan segar pada tip saat ini — mendukung penerbitan versi stabil berikutnya, dan menyatakan dengan jujur apa yang **tidak** terverifikasi.

## 1. Matriks dukungan resmi

Prinsip dari catatan tugas: platform yang belum diuji dinyatakan belum terverifikasi, bukan dianggap didukung.

| Platform | Build & test | SIMD | OpenBLAS | Rust worker | Status |
|---|---|---|---|---|---|
| Windows AMD64 | ✅ CI native + lokal | ✅ job CI (eksperimental) | ✅ kompilasi CI; bench hanya di Linux | ✅ build + lifecycle + bench lokal | **Didukung (primer)** |
| Linux AMD64 | ✅ CI native (+race) | ✅ job CI (eksperimental) | ✅ CI + bench terinstal | ✅ build + test CI (`rust-worker` job) | **Didukung** |
| Linux ARM64 | ✅ CI native (+race) | ✅ job CI (eksperimental) | ✅ kompilasi CI | ⚠️ Tidak diukur; tidak diklaim | **Didukung untuk Go; Rust worker tidak terverifikasi di ARM64** |
| Windows ARM64 | ❌ Tidak ada runner di matriks | — | — | — | **Belum terverifikasi, tidak didukung** |
| macOS (AMD64/ARM64) | ❌ Tidak ada runner di matriks | — | — | — | **Belum terverifikasi, tidak didukung** |
| Platform/OS lain (termasuk mobile/WASM) | ❌ | — | — | — | **Belum terverifikasi, tidak didukung** |

Build inti tidak bergantung pada file atau konfigurasi lokal developer: diverifikasi oleh checkout bersih CI pada ketiga platform resmi, cross-build lokal tiga target, dan (untuk Rust) build bersih dari direktori target kosong. Dependensi native wajib hanya toolchain Go ≥ direktif `go.mod`; CGo hanya dibutuhkan jalur race/BLAS-aktif tertentu dan kegagalannya tampak sebagai error toolchain eksplisit, bukan degradasi diam-diam (rincian di PLATFORM_COMPATIBILITY.md §2).

## 2. Verifikasi build lintas platform

- Go CI pada tip `51d1c6f` (run `48283779403`): test native Windows AMD64, Linux AMD64, Linux ARM64 — masing-masing menjalankan verifier rilis penuh (format, test, vet, race di Linux, build `CGO_ENABLED=0`, binary per command, contoh); SIMD (tiga platform, `GOEXPERIMENT=simd`); accelerator-contract (tiga platform); OpenBLAS build/vet dengan dan tanpa CGo; benchmark smoke Linux. Seluruhnya sukses.
- Job `rust-worker` pada run yang sama: build release + `cargo test` + suite Go–Rust pada Ubuntu — sukses.
- Pemeriksaan lokal tambahan pada tip yang sama: cross-build `GOOS/GOARCH` untuk ketiga target resmi dengan `CGO_ENABLED=0` dan build host dengan `CGO_ENABLED=1` — seluruhnya exit 0.

## 3. Verifikasi runtime dan backend

| Area | Bukti |
|---|---|
| Unit + integration test | Seluruh suite Go CI di atas, termasuk suite interop/inference/compiler/training |
| Pure Go CPU | Jalur wajib di semua job test; baseline semua perbandingan numerik |
| SIMD | Job khusus tiga platform; cakupan terbatas add/sub/mul F32/F64 contiguous sesuai matriks coverage — bukan akselerasi umum |
| OpenBLAS | Differential rank-2 vs referensi dalam toleransi; penolakan batched terkontrol (T25.6) |
| Batched MatMul | Suite konformansi broadcast/edge/NaN/strided + fallback executor (T25.6) |
| ONNX Executor | Lifecycle suite T25.5: isolasi repeated-run, keseimbangan retain/release, recovery gagal/batal, konkurensi terserialisasi, memori terbatas |
| Rust Worker | Suite lifecycle + f64 ekstrem T25.7 (Windows lokal; build+test Linux via CI) |
| Fallback | Seleksi registry berbasis `Supports` dengan keputusan terjelaskan; fallback executor terhitung; `RemoteBackend` fallback pada kegagalan transport — tidak ada retry diam-diam pada kegagalan eksekusi |
| Memory/concurrency | Delta heap repeated-run negatif setelah GC (ONNX); tidak ada `continue-on-error` yang menyembunyikan kegagalan di workflow mana pun |

## 4. Verifikasi arsitektur dan fitur

- **API publik:** diff permukaan API terhadap `v0.2.6` hanya konstanta `Version` (candidate) dan terhadap candidate hanya konstanta versi plus satu metode aditif `ONNXExecutor.FallbackCount()` — tidak ada breaking change tak terdokumentasi pada garis rilis ini. Gate API-compatibility PR tetap menjadi penjaga perubahan berikutnya.
- **Tensor/autograd/compiler:** tercakup suite CI penuh pada ketiga platform; batasan format dan semantiknya terdokumentasi di panduan publik masing-masing.
- **Interop model:** GGUF/ONNX adalah subset terbatas yang dinyatakan eksplisit di panduan interop dan batasan kemampuan; tidak ada klaim eksekusi checkpoint GPTQ/AWQ/EXL2 penuh dan tidak ada kompatibilitas `torch.load`.
- **Discovery backend:** kapabilitas dinyatakan lewat matriks coverage dan keputusan registry yang dapat dijelaskan; tidak ada pemilihan backend diam-diam untuk jalur opsional (Rust worker dan BLAS bersifat opt-in eksplisit).
- **Label eksperimental:** SIMD, accelerator (GPU referensi host-memory; TPU/NPU kontrak tanpa eksekusi fisik), gateway/fleet/distributed di luar bukti lokal/proses, dan polyglot semuanya berlabel eksperimental/terbatas di dokumen publik — tidak ada yang diklaim production-ready.
- **Fitur yang belum tersedia tidak diklaim:** daftarnya adalah known limitations pada §8.

## 5. Performa dan regresi

Pengukuran segar pada tip saat ini (Windows AMD64, Ryzen 5 5600G, Go 1.27.4, `-benchtime=20x`) dibandingkan baseline tercatat T25.6/T25.7:

| Benchmark | Baseline tercatat | Pengukuran kini | Penilaian |
|---|---|---|---|
| MatMul referensi n=128 | 1.34 ms/op | 1.31 ms/op | Dalam noise |
| MatMul referensi n=256 | 9.69 ms/op | 10.07 ms/op | Dalam noise |
| MatMul referensi n=512 | 71.1 ms/op | 69.5 ms/op | Dalam noise |
| Batched referensi (F32/F64, batch=8) | ±50–52 MFLOP/s | ±50–52 MFLOP/s | Konsisten |
| Rust worker n=512 (T25.7, tidak diulang di sini) | 32.9 ms/op vs 71.1 direct | — | Keuntungan konsisten hanya pada ukuran besar |

Tidak teridentifikasi regresi performa: kode yang berubah sejak baseline utamanya adalah jalur executor/pipeline yang tidak menyentuh kernel hot path CPU, dan angka-angka di atas mengonfirmasinya dalam noise pengukuran jangka pendek. Baseline benchmark per platform yang disimpan repo tetap menjadi rujukan regresi CI; angka lokal satu host ini bukan klaim lintas platform. Stabilitas repeated execution dibuktikan oleh suite lifecycle (T25.5) dan memori worker yang stabil (T25.7).

## 6. Dokumentasi dan instalasi

- `validate-docs.ps1` (tautan relatif, cakupan API, YAML) lulus lokal dan di CI pada tip saat ini.
- README/README.id, CHANGELOG, PUBLISHING, RELEASE_ENGINEERING, API_STABILITY, MIGRATION, SUPPORT_POLICY, KNOWN_LIMITATIONS, dan panduan backend/runtime seluruhnya menyebut `v0.2.6` sebagai stable terakhir dan mendokumentasikan bahaya `@latest` secara eksplisit; tidak ada dokumen yang mengklaim fitur di luar batasan §8.
- Instalasi melalui Go Module Proxy untuk candidate `v0.2.7-rc.1` dibuktikan consumer test terpisah (T25.4.7 §6): instalasi, import paket publik, eksekusi contoh, dan test API publik seluruhnya berhasil tanpa akses ke source repository.
- Contoh kode: Example functions di dalam suite Go (dijalankan CI), contoh terbit `cmd/examples` (inference/training/diverifikasi lokal juga), dan contoh di panduan yang dirujuk usage pages.

## 7. Keamanan dan integritas rilis

Bukti rantai yang sudah berjalan pada `v0.2.6` dan candidate (diringkas dari SUPPLY_CHAIN_SECURITY.md dan CANDIDATE_RELEASE_REPORT.md):

- Tag `v0.2.6` dan `v0.2.7-rc.1` terverifikasi signed (`git verify-tag` exit 0, fingerprint signer resmi); `v0.2.5` dan lebih lama berstatus unsigned/tidak terverifikasi secara jujur dan tidak diubah.
- Gerbang `validate-release` membuktikan format tag, kesamaan tag↔`VERSION`↔konstanta, module path, signature/trusted signer, dan identitas commit sebelum pengujian/build/publikasi apa pun.
- Checksum SHA-256 (32 entri) + source manifest (1962 file) + SBOM SPDX 2.3 terikat commit + provenance attestation terverifikasi independen (`gh attestation verify`) — semuanya dibaca ulang dari aset hasil unduhan, bukan hanya dari log workflow.
- GitHub Release candidate terhubung ke tag yang benar, aset lengkap (34), status prerelease benar; Go Proxy dan checksum database mendistribusikan versi candidate dengan Origin yang cocok.

## 8. Known limitations dan fitur yang belum production-ready

Diwariskan apa adanya dari KNOWLEDGE limitations publik dan TASK_25 §5, ditambah hasil review ini:

1. Tidak ada eksekusi kernel fisik GPU/TPU/NPU; GPU adalah referensi host-memory dan TPU/NPU adalah kontrak placement. Tidak ada runtime vendor yang dimuat.
2. GGUF/ONNX adalah subset terbatas; assembly/forward checkpoint terkuantisasi penuh (GPTQ/AWQ/EXL2) tidak diklaim; bundle GoTorch bukan `torch.load`-compatible.
3. RAG/workflow adalah fondasi terbatas tanpa model embedding bawaan; tool in-process bukan sandbox keamanan.
4. Gateway/fleet/distributed: bukti lokal/proses ada, tetapi kualifikasi host fisik terpisah dan pelatihan multi-node produksi belum ditetapkan (gate P21-008, P22-005/006/008, P27-008 tetap terbuka).
5. SIMD eksperimental terbatas operasi; OpenBLAS opsional dan terbatas; Rust worker hanya matmul rank-2 F32/F64 dengan manfaat terukur hanya pada ukuran besar, terverifikasi di Windows (lokal) dan Linux (CI build/test) — bukan ARM64.
6. Benchmark lintas platform yang sebanding untuk semua klaim performa belum ada (P24-008 tetap terbuka); angka di laporan ini adalah pengukuran host tunggal yang dinyatakan apa adanya.
7. Bahaya `@latest`: resolusi tanpa pin tetap menunjuk `v1.0.0` yang ditarik sampai ada rilis di atas `v1.0.0` yang me-retract secara efektif; semua dokumen mengarahkan pin eksplisit.
8. Platform di luar tiga target resmi (Windows ARM64, macOS, dan lainnya) belum terverifikasi dan tidak didukung.

## 9. Blocker dan risiko

- **Blocker P0: tidak ada** untuk penerbitan patch stabil berikutnya di garis yang didukung. Seluruh gerbang T25.4.x dan T25.5–T25.7 selesai dengan bukti; kegagalan historis pipeline semuanya tertutup (daftarnya di PLATFORM_COMPATIBILITY.md §3 dan laporan candidate §7).
- **Risiko P1:** (a) bahaya `@latest` — mitigasi dokumentasi dan pin eksplisit sudah ada, perbaikan mekanis memerlukan rilis di atas `v1.0.0` yang keputusannya di luar review patch ini; (b) signing key tunggal di satu mesin tanpa passphrase — mitigasi ACL profil, rotasi terdokumentasi, dan pendaftaran GitHub manual masih tertunda sebagai tindakan pemilik.
- **Risiko P2:** noise benchmark jangka pendek pada satu host; cakupan ARM64 untuk Rust worker; ketergantungan pada runner CI untuk bukti race lintas platform.

## 10. Keputusan akhir

Berdasarkan §1–§9: **LAYAK diterbitkan sebagai stabil pada garis `v0.x` yang didukung** (Windows AMD64, Linux AMD64, Linux ARM64), dengan syarat publikasi yang sama seperti rilis sebelumnya: penyiapan pada commit yang gate-nya hijau, signed annotated tag, seluruh workflow tag-triggered lulus, dan read-back independen (GitHub Release, proxy, sumdb, consumer) sebelum dinyatakan terbit. Keputusan ini tidak memperluas dukungan ke platform/fitur pada §8 dan tidak mengubah status `latest` apa pun dengan sendirinya.

Persetujuan publikasi final dicatat pada commit yang menutup T25.8 di [TASK_25.md](../internal/planning/TASK_25.md), bersama bukti eksekusi penerbitannya bila disetujui. Sampai persetujuan itu diberikan pemilik repository, dokumen ini sendiri tidak menerbitkan apa pun.

**Bukti penerbitan stable `v0.2.7` (9 Desember 2026):** pemilik repository menyetujui publikasi setelah review ini. Signed annotated tag `v0.2.7` (objek `10be94c3c3bdbf9b075d28453d9cdf8340473616`) pada commit persiapan `d26dd36` diterbitkan melalui kedua workflow otomatis: workflow rilis run `48286141126` sukses penuh termasuk job `Publikasi rilis GitHub`, dan workflow publish run `48286141163` sukses penuh termasuk smoke instalasi tiga platform. Read-back independen: GitHub Release `v0.2.7` berstatus stable (`prerelease=false`, 34 aset, kini menjadi `latest`), notes sama persis dengan section `[0.2.7]` di CHANGELOG, proxy `.info` Origin menunjuk `d26dd36…`, record sumdb hadir (`h1:+wquSixKMQXsjx2wxRK1/ISgeGoJIoc2uozJoUDCwOw=`), pkg.go.dev `@v0.2.7` HTTP 200, consumer terpisah menginstal/menjalankan/menguji dari proxy saja dengan `Version` mencetak `0.2.7`, dan aset hasil unduhan lulus verifikasi hash serta `gh attestation verify`. Sesudah publikasi, `main` dikembalikan ke bentuk development (`VERSION=0.2.7-dev`) dan `BASE_REF` dinaikkan ke `v0.2.7` mengikuti §10 VERSIONING.md. Bahaya `@latest` yang masih menunjuk `v1.0.0` yang ditarik tetap berlaku persis seperti didokumentasikan.

**Addendum T26.5 (9 Desember 2026):** bahaya `@latest` pada paragraf bukti di atas telah ditutup sesudah review ini oleh TASK_26 — successor retract-only `v1.0.1` (signed tag `7df6dbd` pada `be5fcc1`) terpublikasi lewat kedua workflow tag-triggered, dan konsumen bersih terverifikasi menyelesaikan `@latest` ke `v0.2.7` (TASK_26.md §6, T26.4). Paragraf bukti T25.8 di atas dipertahankan tanpa perubahan sebagai catatan historis per momen penerbitan `v0.2.7`; rujukan status kini ada di TASK.md dan TASK_26.md, bukan di dokumen ini.

## 11. Pemetaan terhadap acceptance criteria T25.8

- [x] Seluruh platform yang dinyatakan didukung lulus build — §1–§2 (tiga platform resmi; sisanya dinyatakan belum terverifikasi).
- [x] Seluruh test wajib lulus — §2–§3 (Go CI penuh termasuk race Linux, SIMD, accel-contract, BLAS-tag, rust-worker, dokumentasi).
- [x] Tidak ada blocker P0 — §9.
- [x] Seluruh backend yang dinyatakan didukung memenuhi kontraknya — matriks dan bukti per backend pada §3 bersama dokumen T25.5–T25.7.
- [x] Numerical conformance memenuhi toleransi — §3–§4 dan laporan T25.6/T25.7 yang diringkas.
- [x] Tidak ada kegagalan runtime yang belum ditangani — seluruh kegagalan historis pipeline tertutup dengan resolusi tercatat (§7 dan dokumen induknya).
- [x] Dokumentasi sesuai dengan implementasi — §6 termasuk daftar keterbatasan §8.
- [x] Release integrity telah diverifikasi — §7 (signature, checksum, manifest, SBOM, attestation, read-back aset).
- [x] Go Module Proxy berhasil mendistribusikan module release — terbukti pada `v0.2.6` dan candidate `v0.2.7-rc.1`; untuk stable berikutnya dibuktikan ulang pada penerbitannya.
- [x] Seluruh keterbatasan terdokumentasi — §8.
- [x] Keputusan stable release memiliki bukti pengujian — §10, dengan persetujuan final dicatat bersama eksekusinya.
