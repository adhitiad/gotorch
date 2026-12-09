# Keamanan Supply Chain Release: Checksum, Source Manifest, SBOM, dan Provenance — T25.4.6

> **Status:** Laporan verifikasi per 9 Desember 2026 (T25.4.6) untuk release `v0.2.6`, dengan prosedur yang berlaku untuk setiap rilis berikutnya.
> **Dokumen terkait:** [RELEASE_VALIDATION.md](RELEASE_VALIDATION.md), [TAG_SIGNING.md](TAG_SIGNING.md), [PLATFORM_COMPATIBILITY.md](PLATFORM_COMPATIBILITY.md), [SUPPLY_CHAIN.md](../public/guides/SUPPLY_CHAIN.md), [DEPENDENCIES.md](../public/guides/DEPENDENCIES.md).

Prinsip yang memandu seluruh dokumen ini: **checksum membuktikan integritas file terhadap nilai checksum yang dipercaya; checksum sendiri tidak membuktikan siapa yang membuat file.** Asal-usul dibuktikan oleh rangkaian yang saling mengikat — source manifest yang mencatat commit dan tag, signature pada tag, provenance attestation yang terikat pada digest artefak dan identitas workflow, serta record checksum database untuk distribusi module. Tidak satu pun mekanisme tunggal di bawah ini diklaim lebih dari itu.

## 1. Inventarisasi release assets (`v0.2.6` sebagai contoh terverifikasi)

GitHub Release `v0.2.6` memuat 34 aset, seluruhnya berasal dari satu bundle artefak workflow run `48268621358` (job artifacts) pada commit `030aaf67efde85e9de3001c954e575eee0d8dd4b`:

| Kategori | Jumlah | Rincian |
|---|---:|---|
| Binary command | 30 | 10 command (`dpo`, `examples`, `fleetctl`, `gateway`, `gguf`, `gotorch`, `gotorch-mcp`, `inference`, `lora`, `sft`) × 3 target (`windows/amd64`, `linux/amd64`, `linux/arm64`), masing-masing tidak kosong (6,1–16,1 MB) |
| `SHA256SUMS` | 1 | 32 entri: 30 binary + `SOURCE_SHA256SUMS` + `sbom.spdx.json` |
| `SOURCE_SHA256SUMS` | 1 | Hash SHA-256 atas 1962 file sumber ter-track pada commit tag |
| `manifest.json` | 1 | Source manifest (§3) |
| `sbom.spdx.json` | 1 | SBOM SPDX 2.3 (§4) |

Penamaan aset yang diunggah memakai skema unik `<command>-<target>[.exe]` (mis. `gotorch-linux-amd64`, `gotorch-windows-amd64.exe`) karena nama aset GitHub harus unik per release sedangkan nama binary telanjang berkolisi antar-platform — penyebab kegagalan upload pertama pada run tersebut (HTTP 422). Isi `SHA256SUMS` yang diunggah menulis ulang path bundle (`bin/<target>/<cmd>`) menjadi nama aset unik tersebut, sehingga verifikasi pada direktori datar hasil unduhan tetap berjalan apa adanya (§6). Konten binary tidak berubah oleh penamaan ulang: hash pada `SHA256SUMS` yang diunggah sama persis dengan hash pada bundle teratensi.

## 2. Checksum

- Algoritma: **SHA-256** untuk seluruh aset (§1) dan seluruh file sumber (`SOURCE_SHA256SUMS`).
- Nilai dihitung oleh `.github/scripts/build-release-artifacts.ps1` dari file final di direktori artefak, setelah binary selesai dibangun dan sebelum manifest ditulis; tidak ada checksum yang disalin dari perhitungan build sebelumnya.
- Setiap perubahan satu byte pada file mengubah hash-nya (didemonstrasikan pada laporan §7: flipping satu byte binary Linux mengubah hash sehingga tidak lagi sama dengan entri `SHA256SUMS`).
- `SHA256SUMS` yang diunggah mencakup dirinya secara tidak langsung melalui `manifest.json` yang mencatat hash `SOURCE_SHA256SUMS` dan `sbom.spdx.json`; integritas metadata itu sendiri dipasangkan oleh attestation (§5) untuk file yang menjadi subjeknya.

## 3. Source manifest

`manifest.json` pada bundle rilis mencatat, per rilis:

| Field | Isi untuk `v0.2.6` |
|---|---|
| `version` / `tag` | `0.2.6` / `v0.2.6` |
| `commit` | `030aaf67efde85e9de3001c954e575eee0d8dd4b` (commit bertag yang terlihat pada origin proxy) |
| `go_version` | `go1.27.4` (toolchain yang menjalankan build) |
| `generated_utc` | Waktu pembuatan manifest oleh script build |
| `targets` | `windows/amd64`, `linux/amd64`, `linux/arm64` |
| `source_checksums` / `checksums` / `sbom` | Nama file pendamping (`SOURCE_SHA256SUMS`, `SHA256SUMS`, `sbom.spdx.json`) |
| `sbom_sha256` | Hash SBOM, sama dengan entri `sbom.spdx.json` pada `SHA256SUMS` |
| `artifacts[]` | Per aset: `path`, `target`, `component`, `sha256`, `bytes` — 30 entri yang cocok satu-satu dengan `SHA256SUMS` |

Konfigurasi build yang relevan dicatat di tempat lain yang terikat oleh manifest yang sama: build memakai `CGO_ENABLED=0`, `-trimpath`, `-buildvcs=false` (script build dan README artefak di dalam bundle). Repository asal adalah `https://github.com/adhitiad/gotorch` (objek SBOM `downloadLocation` modul utama dan origin proxy). Verifier `.github/scripts/verify-release-artifacts.ps1` mencocokkan manifest terhadap konstanta versi, terhadap isi `SHA256SUMS` dan ukuran tiap file, terhadap SBOM (namespace harus menunjuk commit yang sama), dan — dengan `-VerifySourceSums` — terhadap checkout commit tag (1962 file pada `v0.2.6`).

Native dependencies dan backend yang dipakai build inti: tidak ada (pure Go, `CGO_ENABLED=0`); dependensi modulnya persis dua entri pada §4. Backend opsional (SIMD/BLAS/accelerator) tidak menyentuh binary command yang dibangun pada jalur rilis inti.

## 4. SBOM

Format: **SPDX JSON 2.3**, digenerate oleh `.github/scripts/generate-sbom.ps1` dari inventaris `go list -m all` pada commit rilis. SBOM adalah inventaris metadata, bukan tanda tangan; integritasnya dilindungi checksum dan attestation seperti aset lain.

Struktur terverifikasi untuk `v0.2.6` (divalidasi dengan parser JSON dan pemeriksaan field wajib SPDX):

- Field wajib hadir: `spdxVersion` (`SPDX-2.3`), `dataLicense` (`CC0-1.0`), `SPDXID`, `name` (`gotorch-0.2.6`), `documentNamespace` (menunjuk URL release `v0.2.6` dan commit `030aaf6…`), `creationInfo` (creator `Tool: gotorch-generate-sbom`), `packages`, `relationships`.
- Paket (lengkap untuk graf modul saat ini — tidak ada dependensi transitif di luar keduanya):

| Paket | Versi | Lisensi | PURL |
|---|---|---|---|
| `github.com/adhitiad/gotorch` | `0.2.6` | MIT | `pkg:golang/github.com/adhitiad/gotorch@0.2.6` |
| `github.com/ebitengine/purego` | `v0.11.3` | Apache-2.0 | `pkg:golang/github.com/ebitengine/purego@v0.11.3` |
| `golang.org/x/sys` | `v0.50.0` | BSD-3-Clause | `pkg:golang/golang.org/x/sys@v0.50.0` |

- Relasi: dokumen `DESCRIBES` modul utama; modul utama `DEPENDS_ON` kedua dependensi.
- Modul yang tidak dikenal tabel lisensi generator dicatat `NOASSERTION` dan ditangani oleh pemeriksaan allowlist supply-chain (`verify-supply-chain.ps1`, `docs/public/guides/DEPENDENCIES.md`), bukan diam-diam dianggap aman.

**Kerentanan yang diketahui:** pada 9 Desember 2026, kueri OSV (`api.osv.dev`, ekosistem Go) untuk `purego v0.11.3` dan `x/sys v0.50.0` mengembalikan nol advisory untuk masing-masing. Ini adalah pemeriksaan titik-waktu terhadap dua dependensi tersebut; ia bukan janji masa depan dan harus diulang pada setiap rilis. SBOM itu sendiri tidak mengklaim status keamanan — ia mencatat identitas agar pemeriksaan semacam ini dapat dilakukan oleh siapa pun.

## 5. Provenance attestation

Workflow rilis menghasilkan GitHub Artifact Attestations (mekanisme Sigstore di balik layar GitHub Actions dengan identitas OIDC job) untuk seluruh binary di `bin/**` dan untuk `sbom.spdx.json`, melalui `actions/attest-build-provenance` pada job artifacts. Konsekuensinya setiap artefak terikat pada:

- digest SHA-256 file yang bersangkutan,
- repository asal `adhitiad/gotorch`,
- commit sumber dan identitas workflow yang menjalankannya.

Verifikasi oleh pihak eksternal tidak memerlukan kepercayaan pada mesin yang mengunduh: `gh attestation verify` mengambil attestation dari GitHub dan mencocokkan digest serta asal-usulnya.

Hasil verifikasi untuk `v0.2.6` (9 Desember 2026, terhadap file hasil unduhan dari bundle workflow): binary Linux, binary Windows, dan `sbom.spdx.json` masing-masing terverifikasi dengan exit 0 dari `gh attestation verify <file> --repo adhitiad/gotorch`.

Catatan remediasi `v0.2.6`: job publish workflow asli gagal hanya pada pengunggahan aset (tabrakan nama, §1), setelah artifacts dan attestation berhasil. Release dilengkapi secara manual dari bundle artefak yang sama tanpa mengubah satu byte pun isinya (hanya penamaan ulang aset untuk keunikan nama GitHub), sehingga attestation yang menunjuk digest file tetap berlaku untuk file yang diunggah pelanggan nama barunya. Perbaikan staging pada workflow (`7f4ee8c`) membuat jalur otomatis memakai skema nama yang sama untuk rilis berikutnya.

## 6. Prosedur verifikasi untuk pengguna dan contributor

Dari direktori kosong mana pun:

```bash
# 1) Unduh aset release (atau subset yang diinginkan) beserta file checksum-nya
gh release download v0.2.6 --repo adhitiad/gotorch

# 2) Integritas file terhadap SHA256SUMS yang diunggah
sha256sum -c SHA256SUMS
# Seluruh 32 entri harus melaporkan OK.

# 3) Asal-usul: cocokkan manifest dengan tag/commit yang diharapkan
python3 -c "import json; m=json.load(open('manifest.json')); print(m['tag'], m['commit'], m['go_version'])"
# Harus menunjukkan tag dan commit yang tercantum pada halaman release.

# 4) Provenance setiap binary dan SBOM
gh attestation verify ./gotorch-linux-amd64 --repo adhitiad/gotorch
gh attestation verify ./sbom.spdx.json --repo adhitiad/gotorch

# 5) Keaslian tag-nya sendiri (lihat TAG_SIGNING.md)
git fetch origin tag v0.2.6
git -c gpg.ssh.allowedSignersFile=.github/signing-keys/allowed_signers verify-tag v0.2.6
```

Di Windows, verifikasi satu file: `(Get-FileHash -Algorithm SHA256 .\gotorch-windows-amd64.exe).Hash.ToLowerInvariant()` dan bandingkan dengan entri bersangkutan pada `SHA256SUMS`.

Untuk distribusi module Go, rantai kepercayaan yang ekuivalen sudah bekerja melalui Go: `go mod download github.com/adhitiad/gotorch@v0.2.6` memverifikasi checksum terhadap `sum.golang.org` (record `h1:/RDgWi0prTNkGblSryVJViuGlpMqZQI1yDT3uWllS5k=`), dan origin VCS pada proxy menunjuk commit bertag yang sama (`030aaf6…`).

## 7. Laporan verifikasi release `v0.2.6`

Tanggal pemeriksaan: 9 Desember 2026. Objek: bundle artefak workflow run `48268621358`, commit `030aaf67efde85e9de3001c954e575eee0d8dd4b`.

| Pemeriksaan | Metode | Hasil |
|---|---|---|
| Checksum seluruh aset | `verify-release-artifacts.ps1 -VerifySourceSums -RequireReleaseNotes` terhadap worktree bersih commit tag (`core.autocrlf=false`) | Lulus: 32 entri `SHA256SUMS`, 30 artefak manifest, SBOM terikat commit, 1962 file sumber cocok |
| Checksum pada salinan terunggah | `sha256sum -c SHA256SUMS` pada direktori staging hasil penamaan ulang | Lulus: 30 binary + SBOM + `SOURCE_SHA256SUMS` seluruhnya OK |
| Deteksi perubahan file | Satu byte dibalik pada salinan binary; hash dihitung ulang | Hash berubah dan tidak lagi sama dengan entri `SHA256SUMS` (deteksi bekerja) |
| SBOM terbaca dan lengkap | Parse JSON + pemeriksaan field wajib SPDX 2.3 + pencocokan paket terhadap `go list -m all` | Lulus: 3 paket dengan versi, lisensi, dan PURL; namespace menunjuk commit tag |
| Kerentanan dependensi | Kueri OSV ekosistem Go untuk kedua dependensi langsung | 0 advisory untuk `purego v0.11.3` dan `x/sys v0.50.0` pada tanggal pemeriksaan |
| Provenance attestation | `gh attestation verify` pada binary Linux, binary Windows, dan SBOM hasil unduhan | Ketiganya exit 0 (terverifikasi) |
| Satu proses build untuk semua artefak | Bundle berasal dari satu job artifacts pada satu run; manifest `generated_utc` tunggal; `SOURCE_SHA256SUMS` dan `sbom_sha256` saling mengikat pada entri yang sama | Terkonfirmasi |
| Tag dan distribusi module | `git verify-tag` dengan allowed signers repo; proxy `.info` origin; sumdb lookup; `go get @v0.2.6` mencetak `Version = 0.2.6`; pkg.go.dev `@v0.2.6` HTTP 200 | Seluruhnya cocok pada commit `030aaf6…` |
| Ketidakpastian yang tersisa | `@latest` masih menunjuk `v1.0.0` yang ditarik (A1 pada audit) | Diketahui dan terdokumentasi; konsumen wajib pin eksplisit. Ini keterbatasan resolusi versi, bukan cacat integritas artefak `v0.2.6`. **Ditutup TASK_26 pada 2026-12-09:** successor retract-only `v1.0.1` terpublikasi (signed tag `7df6dbd`) dan `@latest` terverifikasi menyelesaikan ke `v0.2.7` dari konsumen bersih (TASK_26 §6 T26.4); pin eksplisit tetap dianjurkan. |

## 8. Pemetaan terhadap acceptance criteria T25.4.6

- [x] Semua release assets mempunyai checksum — 32 entri `SHA256SUMS` mencakup 30 binary, SBOM, dan file source sums (§1–§2, §7).
- [x] Checksum sesuai dengan artefak yang dipublikasikan — diverifikasi pada bundle asli dan pada salinan terunggah hasil unduhan (§7).
- [x] Source manifest dapat menunjukkan asal source code — `manifest.json` mencatat repo (melalui SBOM/origin), tag, commit, versi Go, target, dan daftar artefak ber-hash (§3).
- [x] SBOM dapat dibaca menggunakan validator yang sesuai — SPDX JSON 2.3 ter-parse dengan seluruh field wajib (§4).
- [x] SBOM merepresentasikan dependency release — 3 paket yang sama dengan `go list -m all` pada commit rilis, dengan lisensi dan PURL (§4).
- [x] Provenance attestation dapat diverifikasi secara independen — perintah `gh attestation verify` pada §5–§6, dijalankan dengan sukses pada tiga sampel artefak.
- [x] Attestation mengacu pada commit dan digest artefak yang benar — terikat oleh subjek digest pada mekanisme GitHub Artifact Attestations dan terbukti lewat verifikasi di atas atas file hasil unduhan.
- [x] Semua artefak dapat ditelusuri ke satu proses build release — satu job artifacts, satu manifest, satu pasangan checksum yang saling mengikat (§7).
- [x] Prosedur verifikasi tersedia untuk pengguna dan contributor — §6.

Batasan yang dinyatakan: attestation membuktikan file dibangun oleh workflow tersebut dari commit tersebut; ia tidak membuktikan kebenaran kode (itu peran gerbang pengujian dan validasi T25.4.4/T25.4.5), dan SBOM adalah inventaris titik-waktu yang harus diperiksa ulang kerentanannya pada setiap rilis.
