# Kompatibilitas Platform dan Matriks CI Rilis — T25.4.5

> **Status:** Audit dan bukti per 9 Desember 2026 (T25.4.5), berdasarkan [Audit Histori Versi](VERSION_AUDIT.md), [Kebijakan Versioning](VERSIONING.md), dan run CI yang dirujuk di §5.
> **Dokumen terkait:** [RELEASE_VALIDATION.md](RELEASE_VALIDATION.md), [BACKEND_VALIDATION.md](BACKEND_VALIDATION.md), [TEST_FIXTURES.md](TEST_FIXTURES.md), [SUPPORT_POLICY.md](../public/guides/SUPPORT_POLICY.md), [RELEASE_ENGINEERING.md](../public/guides/RELEASE_ENGINEERING.md).

Dokumen ini mencatat platform mana yang benar-benar didukung, apa yang dibutuhkan untuk build native, kegagalan pipeline mana yang pernah terjadi dan bagaimana resolusinya, serta bukti pengujian per platform. Klaim dukungan hanya dibuat sejauh dibuktikan oleh matriks CI §4 dan laporan §5.

## 1. Platform yang didukung resmi

| Platform | Peran | Runner CI | Bukti minimum sebelum tag |
|---|---|---|---|
| Windows AMD64 | Primer (produksi) | `windows-latest` | Test, vet, build `CGO_ENABLED=0`, binary per command, contoh terbit (verify-release.ps1) |
| Linux AMD64 | Kompatibilitas | `ubuntu-latest` | Sama seperti Windows, ditambah race tests |
| Linux ARM64 | Kompatibilitas | `ubuntu-24.04-arm` | Sama seperti Linux AMD64 |

Sistem operasi/arsitektur lain tidak termasuk matriks dukungan. Cross-build lokal tidak menggantikan bukti runner native. Toolchain yang dipakai adalah lini `1.27.x` sesuai direktif `go` pada `go.mod`; verifier rilis menolak toolchain yang lebih lama dari direktif tersebut dengan pesan eksplisit.

## 2. Dependensi native

| Dependensi | Wajib? | Catatan |
|---|---|---|
| Go toolchain ≥ direktif `go.mod` | Ya | `go env GOVERSION` diperiksa verifier; versi lebih tua ditolak dengan pesan yang menyebut minimumnya |
| C compiler (untuk race tests dan build `CGO_ENABLED=1`) | Hanya untuk jalur tersebut | Build rilis inti memakai `CGO_ENABLED=0` dan tidak membutuhkan CGo sama sekali; kegagalan toolchain CGo muncul sebagai error `go` yang biasa, bukan kegagalan tersembunyi |
| OpenBLAS shared library | Tidak, opsional | Hanya untuk build tag `gotorch_blas`. Tanpa library, build tag tersebut di CI tetap terkompilasi (pemuatan library bersifat runtime melalui purego), tetapi operasi BLAS tidak dapat dijalankan; dukungan library adalah tanggung jawab deployment, terdokumentasi di [SUPPLY_CHAIN.md](../public/guides/SUPPLY_CHAIN.md) |
| `GOEXPERIMENT=simd` (lingkungan build) | Tidak, opsional dan eksperimental | Mengaktifkan jalur SIMD; tanpa itu arsitektur yang sama memakai jalur skalar Pure Go. Lihat BACKEND_VALIDATION.md |
| Python + PyTorch + safetensors | Tidak, hanya fixture | Hanya untuk meregenerasi fixture polyglot; tidak pernah dibutuhkan saat build/test/inferensi Go. Lihat TEST_FIXTURES.md |

Tidak ada dependensi native lain yang wajib. `go.mod` hanya memuat dua modul eksternal (`github.com/ebitengine/purego`, `golang.org/x/sys`), tanpa SDK GPU/TPU/NPU apa pun.

## 3. Audit kegagalan pipeline dan resolusinya

| Kejadian | Gejala | Akar penyebab | Resolusi |
|---|---|---|---|
| Tag `v0.2.5` (`7db1bc2`), run `48243970740`/`48243970687` | Verify gagal di ketiga platform native; docs gagal | Fixture tokenizer CRLF (226 vs 243 byte); pemanggilan `gofmt` semua file melampaui batas argumen Windows; test dispatch mengasumsikan urutan backend; satu tautan audit rusak | T25.0 (semantik test dispatch), T25.1 (fixture LF kanonik + regresi CRLF), T25.2 (formatter batch terbatas), T25.3 (tautan + sinkronisasi dokumen) |
| Push `0ba491f`, Go CI `48266573428` | `TestPythonFixtureResolvesAndRejectsUnsupportedMutations` gagal di semua platform | Fixture manifest masih `min_runtime_version = 0.2.5` setelah bump versi ke 0.2.6 | Regenerasi fixture dengan exporter terpaku (`d71a597`): hanya baris `min_runtime_version` berubah; tokenizer/weights byte-identik |
| Tag `v0.2.6`, workflow rilis `48268621358` | Job publish gagal `HTTP 422 ReleaseAsset.name already exists (name=gguf)` setelah release object terbentuk | Nama aset GitHub harus unik per release, tetapi binary dibangun per platform dengan basename yang sama (`bin/<target>/<cmd>`); tabrakan pertama terjadi pada binary Linux kedua | Workflow publish kini men-stage salinan dengan nama unik `<cmd>-<target>[.exe]` dan menulis ulang path pada `SHA256SUMS` yang diunggah agar `sha256sum -c` tetap valid pada direktori datar hasil unduhan. Release `v0.2.6` dilengkapi dari artefak workflow yang teratensi dengan skema penamaan yang sama |
| Push `098dc77` (pengembalian `VERSION` ke bentuk dev), Go CI `48271524381` | `TestPythonFixtureResolvesAndRejectsUnsupportedMutations` gagal di semua platform dan semua job SIMD | Test membandingkan `min_runtime_version` fixture dengan string `gotorch.Version` utuh, yang pada pohon development berbentuk `0.2.6-dev` padahal fixture menyatakan inti rilis `0.2.6` | Test kini membandingkan dengan inti versi runtime (bagian sebelum `-`), yang merupakan semantik yang dimaksud oleh field manifest tersebut (`4f9ca9a`); CI tip sesudahnya hijau penuh |
| Historis (audit A3) | `gh release create` gagal `not a git repository` | Job publish tanpa checkout dan tanpa penyebutan repo | `--repo adhitiad/gotorch` eksplisit pada perintah create |

Tidak ada kegagalan yang disembunyikan: tidak ada `continue-on-error` pada workflow mana pun (terverifikasi dengan pencarian teks pada `.github/workflows/*.yml` per 9 Desember 2026).

## 4. Release CI matrix

| Workflow | Pemicu | Job dan platform |
|---|---|---|
| Go CI (`ci.yml`) | Push `main`, PR | `test` (Windows AMD64, Linux AMD64 + race, Linux ARM64, termasuk verifier rilis penuh di tiap platform), `version-consistency`, `api-compat` (PR saja), `simd` (ketiga platform, `GOEXPERIMENT=simd`), `accel-contract` (ketiga platform, tag `gotorch_tpu/npu/gpu`), `openblas-bench` (Linux AMD64 dengan OpenBLAS terinstal) |
| Documentation validation | Push, PR | Validasi tautan relatif, cakupan API docs, dan YAML (Linux AMD64) |
| License check | Push, PR | Pemeriksaan lisensi dependensi |
| Rilis GoTorch (`release.yml`) | Push tag `v*` | `validate-release` → `verify` (3 platform) + `docs` + `simd` + `accel-contract` → `release-gate` → `artifacts` (build pada SHA tervalidasi, checksum, SBOM, atestasi provenance) → `publish` (GitHub Release dengan aset bernama unik) |
| Publish Go module (`publish-go-module.yml`) | Push tag `v*` | `validate-release` → `verify` (3 platform) → `request-proxy-index` → smoke test instalasi modul (3 platform) |
| Stress and leak checks | Jadwal + dispatch manual | Test suite tag `stress` (Linux AMD64) |
| Performance baselines | Jadwal | Kolektor benchmark multi-platform |

## 5. Laporan hasil pengujian per platform

Bukti pada commit rilis `030aaf6` (tag `v0.2.6`), ditambah pemeriksaan lokal pada hari yang sama:

| Platform | Bukti | Hasil |
|---|---|---|
| Windows AMD64 | Go CI `48267622435` job test + SIMD + accel; workflow publish smoke | Sukses |
| Linux AMD64 | Go CI `48267622435` (termasuk race pada verifier dan job verifikasi rilis workflow publish `48268621343`) | Sukses |
| Linux ARM64 | Go CI `48267622435`; workflow publish `48268621343` | Sukses |
| Lokal Windows AMD64 (9 Des 2026) | Cross-build `CGO_ENABLED=0` untuk windows/amd64, linux/amd64, linux/arm64; build host `CGO_ENABLED=1`; `GOEXPERIMENT=simd go test ./src/compute/ ./src/inspect/`; `go vet -tags=gotorch_blas ./src/compute/` | Semua exit 0 |

Catatan kejujuran bukti: run tag-triggered `v0.2.6` untuk workflow publish module sukses penuh, sedangkan workflow rilis gagal hanya pada pengunggahan aset GitHub (job artifacts dan atestasinya sukses) karena tabrakan nama aset pada §3. Kegagalan itu tidak menyembunyikan kegagalan pengujian apa pun, tetapi berarti bukti "GitHub Release terbit dari workflow" baru lengkap setelah remediasi pengunggahan pada rilis yang sama dan perbaikan staging pada workflow untuk rilis berikutnya.

## 6. Instruksi build native yang terdokumentasi

```bash
# Build inti (Pure Go, tanpa CGo) — semua platform yang didukung
CGO_ENABLED=0 go build ./...

# Cross-build contoh
CGO_ENABLED=0 GOOS=windows GOARCH=amd64 go build ./...
CGO_ENABLED=0 GOOS=linux   GOARCH=amd64 go build ./...
CGO_ENABLED=0 GOOS=linux   GOARCH=arm64 go build ./...

# Race tests (membutuhkan CGo; hanya dijalankan CI pada runner Linux)
go test -race ./...

# SIMD eksperimental (hanya arsitektur/platform pada BACKEND_VALIDATION.md)
GOEXPERIMENT=simd go test ./...
```

Bila dependensi native untuk jalur opsional tidak tersedia, kegagalannya tampak sebagai error toolchain/pemuatan library yang eksplisit dari perintah yang dijalankan (mis. `go` menolak toolchain lebih tua pada verifier rilis, atau adapter BLAS gagal memuat library saat runtime). Tidak ada jalur yang diam-diam menurunkan kemampuan tanpa jejak: pemilihan backend diekspos melalui API inspeksi yang terdokumentasi.
