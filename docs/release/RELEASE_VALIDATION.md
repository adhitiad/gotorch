# Validasi Release pada Workflow — T25.4.4

> **Status:** Ditetapkan 9 Desember 2026 sebagai hasil T25.4.4, melengkapi [TAG_SIGNING.md](TAG_SIGNING.md) (T25.4.3) dan [VERSIONING.md](VERSIONING.md) (T25.4.1) berdasarkan [Audit Histori Versi](VERSION_AUDIT.md) (T25.4.0).
> **Checklist kanonis:** [TASK_25.md](../internal/planning/TASK_25.md) bagian T25.4.

Prinsip utama: **release harus berasal dari source code yang identitasnya sudah diverifikasi, bukan sekadar dari workflow yang berhasil dijalankan.** Workflow tag-triggered tidak boleh melanjutkan ke pengujian (apalagi build dan publikasi) hanya karena terpicu oleh push tag; ia harus membuktikan terlebih dahulu bahwa tag, versi source, signature, dan target commit semuanya adalah yang dimaksudkan.

## 1. Arsitektur workflow

Kedua workflow yang terpicu oleh push tag memakai gerbang yang sama dan memisahkan peran secara eksplisit. Job pertama selalu `validate-release`; tidak ada job pengujian, build, atau publikasi yang berjalan sebelum gerbang ini lulus.

`release.yml`:

```text
validate-release ──► verify (matriks native) ──┐
                 ├─► docs                      │
                 ├─► simd                      ├─► release-gate ──► artifacts ──► publish
                 └─► accel-contract ───────────┘     (build, SHA        (GitHub
                                                      eksplisit)         Release)
```

`publish-go-module.yml`:

```text
validate-release ──► verify (matriks native) ──► request-proxy-index ──► smoke-test-module
```

Pemisahan peran:

| Fase | Job | Peran |
|---|---|---|
| Validasi | `validate-release` | Satu-satunya gerbang identitas. Menjalankan `validate-release-tag.ps1` yang mengomposisikan pemeriksaan §2, lalu menerbitkan output `commit` (SHA penuh) dan `version` untuk fase berikutnya. |
| Pengujian | `verify`, `docs`, `simd`, `accel-contract` | Membuktikan source pada commit yang sama lulus seluruh suite native. Semuanya `needs: validate-release`. |
| Build | `artifacts` | Membangun binary dan checksum hanya dari checkout pada `needs.validate-release.outputs.commit` (SHA eksplisit, bukan nama ref yang dapat bergerak). |
| Signing (verifikasi) | bagian dari `validate-release` | Signature tag diverifikasi di gerbang validasi melalui `verify-tag-signature.ps1` sebelum pengujian apa pun berjalan; penandatanganan sendiri terjadi di workstation pemilik mengikuti TAG_SIGNING.md. Job `Tag signature` tersendiri dari T25.4.3 kini terserap ke dalam gerbang ini. |
| Publikasi | `publish` / `request-proxy-index` | Hanya berjalan setelah seluruh fase di atas hijau (`needs` berantai sampai ke artifacts / verify). |

## 2. Pemeriksaan yang dijalankan gerbang

Script tunggal [`.github/scripts/validate-release-tag.ps1`](../../.github/scripts/validate-release-tag.ps1), dengan parameter `-Tag`, `-ExpectedSha` (dari `github.sha`), `-AllowedBranch` (`main`), dan `-GitHubOutputFile` untuk output job. Script mengomposisikan script yang sudah ada dan menambahkan pemeriksaan identitas commit:

| # | Pemeriksaan | Sumber | Gagal bila |
|---|---|---|---|
| 1 | Format tag SemVer ketat, prefix `v`, tanpa build metadata, tanpa nol di depan | `validate-release-tag.ps1` | `1.2.3`, `v1.2`, `v01.2.3`, `v1.2.3+build`, dst. |
| 2 | Tag adalah annotated tag, memuat SSH signature, signer termasuk trusted signer (pencocokan fingerprint terhadap turunan `.github/signing-keys/allowed_signers`) | `verify-tag-signature.ps1` (T25.4.3) | Lightweight tag, tanpa signature, signature oleh kunci tak dikenal, daftar signer kosong/hilang |
| 3 | Tag sama dengan isi `VERSION`; `VERSION` sama dengan `gotorch.Version` dan default `Makefile VERSION`; `BASE_REF` valid dan tidak melampaui `VERSION`; path modul `go.mod` sesuai major; tag lebih besar dari `BASE_REF` (anti-reuse) | `check-version-consistency.ps1 -Tag` (T25.4.1) | Drift antar-sumber versi dalam bentuk apa pun, bentuk `-dev` yang mau ditag, nomor yang dipakai ulang, retract yang hanya terbit di versi lebih rendah dari versi yang ditarik, `BASE_REF` yang menunjuk versi yang ditarik |
| 4 | Tag menunjuk commit yang tersedia; resolusi menghasilkan SHA penuh | Git di validator | Tag yatim / objek hilang |
| 5 | SHA target sama dengan `ExpectedSha` dari workflow, dan `HEAD` checkout sama dengan keduanya | Git di validator | Workflow berjalan pada commit berbeda dari yang terpicu tag |
| 6 | Commit target adalah ancestor dari `origin/main` (di-fetch eksplisit bila ref belum ada) | Git di validator | Commit dari branch lain, commit orphan, atau ref branch tidak dapat diverifikasi (fail-closed) |
| 7 | Working tree bersih | `git status --porcelain` | Ada perubahan belum ter-commit yang membuat source berbeda dari target commit |
| 8 | Commit tidak berubah selama validasi berjalan (resolusi tag dan `HEAD` dibaca ulang di akhir dan dibandingkan) | Git di validator | Ref bergerak di tengah validasi (TOCTOU) |

Semua kegagalan bersifat fail-closed: script mengumpulkan masalah, menampilkannya, lalu melempar pengecualian sehingga job gagal dan tidak ada job turunan yang berjalan.

## 3. Kondisi yang menyebabkan release ditolak

Release ditolak — workflow berhenti tanpa artefak, tanpa GitHub Release, dan tanpa permintaan ke Go proxy — bila salah satu berikut terjadi:

1. Format tag tidak valid SemVer, tanpa prefix `v`, memakai build metadata, atau memakai nol di depan.
2. Tag bukan annotated tag.
3. Tag tidak memiliki SSH signature, atau signature tidak valid.
4. Signer tidak ada dalam daftar trusted signer (termasuk signature valid secara kriptografis oleh kunci lain).
5. Versi tag berbeda dari isi `VERSION`.
6. `gotorch.Version` berbeda dari `VERSION`.
7. Default `Makefile VERSION` berbeda dari `VERSION`.
8. Path modul `go.mod` tidak sesuai major version (mis. major ≥2 tanpa suffix `/vN` yang sama, atau suffix berlebih untuk major 0/1).
9. Nomor versi yang hendak ditag tidak lebih besar dari `BASE_REF` (pemakaian ulang).
10. `VERSION` masih berbentuk development (`-dev`) pada saat pengetagan.
11. Tag tidak menunjuk commit yang tersedia, atau resolusinya bukan SHA penuh.
12. SHA target berbeda dari SHA yang dibawa workflow pemicu (`github.sha`), atau `HEAD` checkout berbeda dari target commit.
13. Commit target bukan ancestor dari branch yang diizinkan (`main`).
14. Working tree tidak bersih pada saat validasi.
15. Commit berubah selama validasi berjalan.

## 4. Ketertelusuran commit SHA

- Job `validate-release` menerbitkan output `commit` dan `version`; output ini terlihat pada halaman run GitHub Actions dan dirujuk oleh pencocokan §2 #5.
- Job `artifacts` melakukan checkout pada `ref` yang sama persis dengan output tersebut — SHA eksplisit, bukan nama branch atau tag yang dapat bergerak bila ruleset suatu hari berubah.
- Manifest artefak rilis yang dibangun oleh pipeline mencatat commit dan versi yang sama dan diverifikasi ulang oleh `verify-release-artifacts.ps1` terhadap checkout bertag.

## 5. Pengujian skenario

Script [`.github/scripts/test-validate-release-tag.ps1`](../../.github/scripts/test-validate-release-tag.ps1) membuat clone temporer dari repository, memindahkannya ke commit tag signed asli, lalu menjalankan validator terhadap skenario berikut. Clone dan seluruh tag uji hanya ada di direktori temporer dan dihapus sesudahnya; repository asal tidak pernah diubah oleh harness.

| Skenario | Hasil yang diharapkan |
|---|---|
| Tag signed asli, SHA cocok, tree bersih | Lulus |
| Annotated tag tanpa signature | Gagal (tidak memiliki SSH signature) |
| Lightweight tag | Gagal (bukan annotated tag) |
| Tag ditandatangani kunci di luar daftar tepercaya | Gagal |
| Tag tanpa prefix `v` | Gagal (prefix `v` wajib) |
| Tag bernol di depan (`v01.2.3`) | Gagal (bukan SemVer) |
| Tag berbeda dari `VERSION` (`v0.2.7` vs `0.2.6`) | Gagal (tidak sama dengan isi VERSION) |
| `gotorch.Version` menyimpang | Gagal |
| Path modul menyimpang dari major | Gagal |
| Working tree kotor | Gagal |
| `ExpectedSha` salah | Gagal |
| Commit orphan di luar branch yang diizinkan | Gagal (branch yang diizinkan) |

Menjalankan secara lokal (dari root repository):

```powershell
pwsh -NoProfile -File .github/scripts/test-validate-release-tag.ps1
pwsh -NoProfile -File .github/scripts/validate-release-tag.ps1 -Tag v0.2.6 -ExpectedSha <40-hex-sha>
```

## 6. Keterbatasan yang dinyatakan

- Pemeriksaan "commit tidak berubah" (§2 #8) bersifat intra-job. Perlindungan antar-job dan antar-waktu bertumpu pada dua hal lain yang dinyatakan eksplisit: ruleset immutable tag yang melarang pemindahan/pengetag-ulang `v*` tanpa bypass, dan checkout artefak pada SHA eksplisit hasil gerbang. Menghapus ruleset tersebut akan membuka kembali jendela TOCTOU antar-job.
- Pemeriksaan asal branch mem-fetch `origin/main` bila ref-nya belum ada di checkout; bila pengambilan itu gagal (mis. tidak ada kredensial baca), validasi gagal secara fail-closed daripada diam-diam melewatkan pemeriksaan.
- Kepercayaan pada daftar signer mengikuti catatan bootstrap di TAG_SIGNING.md §5: CI memakai `allowed_signers` dari tree bertag; pemeriksaan independen yang ketat mengambilnya dari ref tepercaya terpisah.
- Gerbang ini membuktikan identitas source yang dibuild; ia tidak dengan sendirinya membuktikan kebenaran kode — itu peran fase pengujian serta checksums, manifest, dan provenance yang sudah ada pada pipeline.

## 7. Pemetaan terhadap acceptance criteria T25.4.4

- [x] Tag tidak valid menyebabkan workflow gagal — §2 #1, job pertama di kedua workflow.
- [x] Versi tag berbeda dari `VERSION` menyebabkan workflow gagal — §2 #3 (`-Tag` diteruskan ke pemeriksa konsistensi).
- [x] Ketidaksesuaian `gotorch.Version` menyebabkan workflow gagal — §2 #3 (transitif melalui `VERSION`, dengan pesan drift eksplisit dari pemeriksa konsistensi).
- [x] Target commit tidak sesuai menyebabkan workflow gagal — §2 #4–#8 (ketersediaan, ExpectedSha, HEAD, asal branch, kebersihan, immutabilitas selama validasi).
- [x] Signature tidak valid menyebabkan workflow gagal — §2 #2 (termasuk signer tak dikenal dan lightweight tag).
- [x] Workflow tidak dapat melanjutkan publikasi ketika validasi gagal — rantai `needs` §1: artefak dan publikasi adalah turunan berantai dari gerbang.
- [x] Commit SHA yang digunakan untuk build dapat ditelusuri — output job `validate-release` dan checkout artefak berbasis SHA eksplisit (§4).
- [x] Hasil validasi dapat diperiksa melalui GitHub Actions — job `validate-release`/`Validasi release` pada kedua workflow mempublikasikan langkah, output, dan pesan kegagalan terperinci sebagai bukti run.

Satu-satunya penyesuaian yang disengaja terhadap ruang lingkup awal: job `Tag signature` tersendiri dari T25.4.3 digantikan gerbang terpadu `validate-release` yang tetap menjalankan pemeriksaan signature yang sama persis melalui script yang sama, sehingga tidak ada pemeriksaan yang hilang — hanya dipindah ke hulu rantai `needs` yang benar.
