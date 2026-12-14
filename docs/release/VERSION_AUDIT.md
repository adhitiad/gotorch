# Audit Histori Versi GoTorch — T25.4.0

> **Task:** T25.4.0 — Audit Seluruh Tag, Release Object, Go Proxy, dan Histori Versi
> **Tanggal audit:** 9 Desember 2026 (15:52 +07:00 / 08:52Z)
> **Commit HEAD saat audit:** `72740397942c4c498f9f52d4d429ed52096b51a7` ("docs: record roadmap verification and remaining metadata gate", 2026-12-09 15:27:27 +07:00)
> **Sifat audit:** read-only. Tidak ada tag, branch, release, atau histori Git yang diubah, dibuat, dipindah, atau dihapus selama audit. Keputusan perubahan hanya boleh diambil pada T25.4.1 dan dilaksanakan pada T25.4.2.
> **Checklist kanonis:** [TASK_25.md](../internal/planning/TASK_25.md) bagian T25.4.

## 1. Kesimpulan eksekutif

1. **Jumlah versi yang benar-benar pernah terpublikasi sebagai Go module adalah 5**: `v0.1.0-alpha.1`, `v0.1.2-rc`, `v0.1.2`, `v1.0.0`, `v0.2.5`. Kelimanya ada di Go Module Proxy (`proxy.golang.org`) dan di Go Checksum Database (`sum.golang.org`). Versi `v1.0.0-rc` hanya pernah ada sebagai nilai `gotorch.Version` di satu commit; tidak pernah menjadi tag yang terpublikasi. Nomor `v0.2.0`–`v0.2.4` tidak pernah dipakai.
2. **GitHub Release untuk seluruh histori adalah nol.** Bukan karena belum dibuat sama sekali — workflow rilis pernah memuncak pada pembuatan release untuk `v0.1.2` dan `v1.0.0`, tetapi langkah publikasinya gagal karena job dijalankan tanpa checkout (lihat anomali A3). Akibatnya tidak ada satu pun versi yang memiliki release object, notes, binary, atau checksum file di GitHub.
3. **Satu-satunya tag yang tersisa di remote saat ini adalah `v0.2.5`** (annotated tag `cf98d2b` → commit `7db1bc2`). Tag `v0.1.0-alpha.1`, `v0.1.2-rc`, `v0.1.2`, dan `v1.0.0` pernah ada (bukti: Origin proxy, record checksum database, workflow run yang bertahan, dan dua tag object yang masih menggantung di object store lokal), tetapi ref-nya sudah tidak ada di GitHub. Ruleset "Immutable release tags" baru aktif sejak 7 Desember 2026, yaitu setelah penghapusan-penghapusan itu terjadi.
4. **Direktif `retract v1.0.0` di `go.mod` berfungsi hanya sebagai pernyataan kebijakan, bukan sebagai pengalihan mekanis.** Dengan Go 1.27.4 dan `proxy.golang.org`, `@latest` dan `go get -u` dari `v0.2.5` sama-sama mendarat di `v1.0.0` (anomali A1). Halaman tanpa versi di pkg.go.dev juga menampilkan `v1.0.0`.
5. **Versi yang dinyatakan dokumen sebagai release saat ini, `v0.2.5`, menunjuk commit yang gagal verifikasi native di ketiga platform** pada run tag-triggered-nya (run `48243970740` dan `48243970687`, keduanya `failure`; job artifacts/publish/proxy-request ter-`skipped`). Perbaikan-perbaikan T25.0–T25.3 mendarat setelah tag tersebut (anomali A2).

### Versi terbaru yang valid — jawaban berbasis bukti

- **Tertinggi menurut SemVer dan yang dipilih `@latest`:** `v1.0.0` — tetapi versi ini dinyatakan ditarik oleh `go.mod` pada `v0.2.5` dan HEAD.
- **Versi non-retracted tertinggi yang masih dapat diunduh secara eksplisit:** `v0.2.5` — identitas tag↔commit↔`gotorch.Version`↔proxy konsisten, tetapi commit tag-nya gagal gate rilis repo sendiri (A2), tidak memiliki GitHub Release (A3), dan tidak memiliki section `[0.2.5]` di CHANGELOG (A5).
- **Versi terakhir yang memenuhi identitas + verifikasi hijau pada tag-nya:** `v0.1.2` — dengan cacat yang sama pada sisi GitHub Release (A3) dan tag GitHub-nya kini sudah tidak ada (A6).

Kesimpulan audit: **tidak ada versi yang memenuhi seluruh kriteria "current release" menurut dokumen repo sendiri** ([PUBLISHING](../public/guides/PUBLISHING.md), [API_STABILITY](../public/guides/API_STABILITY.md)). Menetapkan baseline pengganti adalah keputusan T25.4.1, bukan modifikasi pada audit ini. Dua anggapan yang ditolak audit secara eksplisit: (a) "retract di `v0.2.5` sudah menyelesaikan `v1.0.0`" — dibantah pengujian `@latest` pada §6; (b) "`v0.2.5` aman dijadikan baseline hanya karena dokumen menyebutnya current release" — dibantah kegagalan run tag-triggered pada A2.

## 2. Metode dan batas bukti

Audit dilakukan dengan pembacaan saja:

- Git lokal: `git tag -l`, `git for-each-ref refs/tags`, `git ls-remote --tags origin`, `git cat-file --batch-all-objects --batch-check` (inventarisasi tag object), `git fsck --full --strict`, `git verify-tag`, `git log/show` pada histori `gotorch.go`, `Makefile`, `go.mod`, `CHANGELOG.md`, dan kedua workflow rilis.
- GitHub (API read-only, akun pemilik): REST `GET /repos/adhitiad/gotorch/tags`, `GET .../git/refs/tags`, `GET .../releases`, GraphQL `releases(first:100)` (termasuk draft untuk viewer pemilik), `GET .../rulesets/28914995`, daftar run workflow `release.yml` dan `publish-go-module.yml` beserta log job yang gagal, dan read-back metadata repository.
- Go Proxy dan Checksum Database: `GET https://proxy.golang.org/github.com/adhitiad/gotorch/@v/list`, `@v/<versi>.info`, `@v/<versi>.mod` untuk setiap kandidat versi, `https://sum.golang.org/lookup/github.com/adhitiad/gotorch@<versi>`, serta pengujian perilaku nyata dengan Go 1.27.4 (`go list -m -versions`, `go mod download -json`, `go get @latest`, `go get -u`) pada direktori temporer di luar repository dengan `GOPROXY=https://proxy.golang.org` dan `GOSUMDB=sum.golang.org`.
- pkg.go.dev: halaman module tanpa versi dan halaman versi `v0.2.5`.

Perangkat: Windows AMD64, Go 1.27.4, `gh` 2.100.0, repository `adhitiad/gotorch` (dibuat 2026-11-27T01:50:03Z, branch default `main`).

Batas bukti yang dinyatakan secara eksplisit:

- Tanggal dan aktor penghapusan tag-tag pra-ruleset tidak ditemukan: GitHub Events API (tiga halaman pertama) tidak memuat event push/delete untuk ref tag. Keberadaan tag lama dibuktikan melalui Origin proxy, checksum database, workflow run yang bertahan setelah tag terhapus, dan tag object lokal yang menggantung.
- Tag object untuk `v0.1.0-alpha.1` dan `v1.0.0` tidak ada di object store lokal saat audit (hanya tiga tag object yang ada: `v0.1.2-rc`, `v0.1.2`, `v0.2.5`). Ketiadaan di clone ini bukan bukti bahwa tag object itu tidak pernah ada.
- Kesimpulan "tag `v1.0.0-rc` tidak pernah dipush" adalah kesimpulan berbasis ketiadaan bukti publikasi (tidak ada workflow run, tidak ada record proxy/sumdb, tidak ada tag object), bukan bukti mutlak tentang keadaan mesin lokal mana pun di masa lalu.

## 3. Tabel rekonsiliasi semua versi

Hash commit ditulis penuh agar dapat diverifikasi dengan `git show`. "GH Release" selalu merujuk object GitHub Release (termasuk draft).

| Versi | Commit target | Tag Git | GH Release | `gotorch.Version` di commit | `Makefile VERSION` | CHANGELOG di commit | Go Proxy | SumDB | Workflow pada push tag |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `0.0.0-dev` (nilai pra-rilis, bukan rilis) | `7d74cdf` (2026-11-27) | tidak pernah ditag sebagai versi ini | tidak ada | `0.0.0-dev` | — (belum ada variabel) | hanya `Unreleased` | 404 | 404 | tidak ada |
| `v0.1.0-alpha.1` | `1157abbcbdd7924ec4c16f663091f2a803cf2699` (2026-11-27T03:19:02Z) | pernah ada di remote (Origin proxy); kini **tidak ada** ref maupun tag object lokal | tidak ada | `0.0.0-dev` ✗ | — (tidak ada variabel) | hanya `Unreleased` | ada | ada | tidak ada run; kedua workflow rilis belum ada di commit ini |
| `v0.1.2-rc` | `711954896a4da5d22880dd75d74a4f71c1eb396f` (2026-11-30T08:37:10Z) | annotated object `96484f918f223ef8757640cd5225429352c2516c` masih ada lokal (menggantung); ref remote **tidak ada** | tidak ada | `0.1.0-alpha.1` ✗ | `0.1.0-alpha.1` ✗ | hanya `Unreleased` | ada | ada | `release.yml` run `46386779468` **failure** (verify Linux), `publish-go-module.yml` run `46386779514` **failure**; job proxy ter-skip |
| `v0.1.2` | `ad5df0e638f87a9c01ceb864ab8f8e3c0ad8a176` (2026-11-30T15:01:11Z) | annotated object `379e228b467a91abc63b6ad1385f49e7697e4ae0` masih ada lokal (menggantung); ref remote **tidak ada** | tidak ada (langkah publish gagal, A3) | `0.1.2` ✓ | `0.1.2` ✓ | `[0.1.2]` ✓ | ada | ada | publish run `46448725735` **success**; release run `46448726277` verify+artifacts success, publish **failure** |
| `v1.0.0-rc` | `bb2361368c6b44b9bc2a57c0f940d5f978584c2d` (2026-12-01T02:27:31Z) | tidak pernah terpublikasi (tidak ada ref, tidak ada tag object) | tidak ada | `1.0.0-rc` ✓ | `0.1.2` ✗ | `[1.0.0-rc]` ✓ (section ini kemudian diganti `[1.0.0]`) | 404 | 404 | tidak ada run untuk tag ini, padahal kedua workflow sudah ada di commit |
| `v1.0.0` | `2a6db20040b346280fb0fcbaf13d9cf4a4246f02` (2026-12-01T04:39:45Z) | pernah ada di remote; kini **tidak ada** ref maupun tag object lokal | tidak ada (langkah publish gagal, A3) | `1.0.0` ✓ | `0.1.2` ✗ | `[1.0.0]` ✓ tetapi tanpa catatan retract dan masih menyatakan "first stable major release" | ada (cache immutable proxy tidak ikut terhapus) | ada | publish run `46577713802` **success**; release run `46577713787` verify+artifacts success, publish **failure** |
| `v0.2.0`–`v0.2.4` | — | tidak pernah ada | tidak ada | tidak pernah ditetapkan (histori `gotorch.go` lengkap: `0.0.0-dev` → `0.1.0-alpha.1` → `0.1.2` → `1.0.0-rc` → `1.0.0` → `0.2.5`) | tidak pernah | tidak ada section | 404 untuk kelimanya | 404 untuk kelimanya | tidak ada |
| `v0.2.5` | `7db1bc2d42dbf50dc99e451eb33c1fe7ff0405c3` (2026-12-09T06:28:22Z) | annotated object `cf98d2bbb46404536e6ea0b15b65905e8a31853c`; lokal = remote ✓ | tidak ada (release-gate ter-skip) | `0.2.5` ✓ | `0.2.5` ✓ | **tidak ada** `[0.2.5]`; hanya `Unreleased`, `[1.0.0]`, `[0.1.2]` | ada | ada | `release.yml` run `48243970740` **failure**; `publish-go-module.yml` run `48243970687` **failure** (A2) |
| HEAD `main` (belum ditag) | `72740397942c4c498f9f52d4d429ed52096b51a7` (2026-12-09T08:27:27Z) | `git describe` = `v0.2.5-28-g7274039` | tidak relevan | masih `0.2.5` | `0.2.5` (`BASE_REF v0.2.5`) | tetap tanpa `[0.2.5]` | — | — | Go CI pada HEAD: run `48261017889` success; docs validation run `48261017685` success |

## 4. Kronologi histori versi

Semua commit kandidat adalah ancestor dari `main` dan tersusun linear: `1157abb` → `7119548` → `ad5df0e` → `bb23613` → `2a6db20` → `7db1bc2` → HEAD. Tidak ditemukan dua tag berbeda yang menunjuk commit yang sama (tidak ada tag duplikat dalam arti target ganda).

1. **2026-11-27 — scaffold `0.0.0-dev`.** Commit `7d74cdf` menetapkan `Version = "0.0.0-dev"`. Pada hari yang sama, commit `8084515` di branch pengembangan menetapkan `0.1.0-alpha.1` dan menambahkan workflow `publish-go-module.yml`.
2. **2026-11-27 10:19 +07 — tag `v0.1.0-alpha.1` jatuh pada commit yang salah.** Merge commit `1157abb` di `main` (parents `4f9d981` dan `9670b32`) adalah commit yang menjadi Origin versi ini di proxy, tetapi pada commit itu `gotorch.Version` masih `0.0.0-dev`, `Makefile` belum memiliki variabel `VERSION`, dan kedua workflow rilis belum ada di tree. Commit `8084515` yang menetapkan versi tersebut bukan ancestor dari merge ini; ia baru masuk `main` melalui merge berikutnya (`693bbe3`).
3. **2026-11-30 15:37 +07 — tag `v0.1.2-rc` dengan identitas tidak cocok.** Annotated tag (`96484f9`, tagger 2026-11-30T09:02:08Z) menunjuk `7119548`, yang `Version` dan `Makefile VERSION`-nya masih `0.1.0-alpha.1`. Run tag-triggered gagal di Linux (`TestSessionConcurrentSubmit`), sehingga job permintaan proxy ter-skip — namun proxy dan sumdb tetap memiliki `v0.1.2-rc`, yang berarti pengambilan versi terjadi di luar workflow (pengunduhan manual atau permintaan pkg.go.dev tidak dapat dibedakan dari bukti yang tersedia).
4. **2026-11-30 22:01 +07 — `v0.1.2` adalah rilis dengan identitas yang benar saat itu.** Commit `ad5df0e` menyelaraskan `Version`, `Makefile`, dan section `[0.1.2]`. Publish workflow berhasil penuh termasuk meminta versi dari proxy. Release workflow berhasil sampai artifacts, lalu gagal pada `gh release create` karena bukan repository Git (A3).
5. **2026-12-01 — `1.0.0-rc` hanya di commit, lalu `v1.0.0` ditag.** Commit `bb23613` menetapkan `1.0.0-rc` beserta section changelog-nya, tetapi tidak ada bukti tag pernah dipush. Beberapa jam kemudian commit `2a6db20` menetapkan `1.0.0`, mengganti section changelog menjadi `[1.0.0]`, dan ditag `v1.0.0`. `Makefile VERSION` pada commit ini masih `0.1.2`. Publish workflow berhasil; release workflow kembali gagal pada langkah yang sama (A3). Secara Go module semantics, `v1.0.0` pada path tanpa suffix adalah sah (suffix `/vN` baru wajib mulai `v2`), jadi pesan commit "tanpa module path /v2" bukan pelanggaran; masalahnya adalah kesiapan rilis yang kemudian diakui sendiri oleh repo melalui retract.
6. **2026-12-01 s.d. 2026-12-09 — `Version` tetap `1.0.0` di `main`** sementara pekerjaan lain berlanjut (70 commit antara commit `v1.0.0` dan commit `v0.2.5`).
7. **2026-12-09 12:55 +07 — penomoran turun ke `0.2.5`.** Commit `f7401af` ("Versi: ubah v1.0.0 menjadi v0.2.5") mengubah `Version` dan `Makefile` ke `0.2.5` pada 13 file. Tidak ada commit, tag, maupun record proxy untuk `0.2.0`–`0.2.4`; nomor patch `.5` tidak memiliki pendahulu yang pernah terpublikasi.
8. **2026-12-09 13:28 +07 — retract dan tag `v0.2.5`.** Commit `7db1bc2` menambahkan `retract v1.0.0` pada `go.mod`, lalu annotated tag `v0.2.5` (`cf98d2b`, tagger 2026-12-09T06:28:27Z) dipush. Kedua workflow tag-triggered gagal pada commit ini (A2). Proxy tetap memiliki `v0.2.5` meskipun job permintaan proxy di workflow ter-skip.
9. **2026-12-09 sore — perbaikan T25.0–T25.3 mendarat setelah tag.** 28 commit setelah `7db1bc2` sampai HEAD `7274039` memperbaiki penyebab kegagalan A2, tetapi tanpa men-tag ulang dan tanpa mengubah `Version`/`Makefile` dari `0.2.5`.
10. **2026-12-07 dan 2026-12-09 — ruleset tag immutable.** Ruleset "Immutable release tags" (ID `28914995`, target `refs/tags/v*`, aturan `deletion` + `non_fast_forward`, tanpa bypass) dibuat 2026-12-07T14:20:21+07:00 dan diperbarui 2026-12-09T13:52:02+07:00 — setelah tag `v0.2.5` dipush. Sejak ruleset aktif, tag `v0.2.5` tidak dapat dihapus atau dipindah untuk "memperbaiki" A2.

## 5. GitHub Releases

- REST `GET /repos/adhitiad/gotorch/releases` (termasuk pagination): `[]`.
- GraphQL `releases(first:100)`: `totalCount: 0`, `nodes: []` — dengan viewer pemilik (`adhitiad`), sehingga draft pun akan terlihat bila ada. Tidak ada draft dan tidak ada prerelease.
- `gh release list`: kosong.

Pemetaan yang diminta acceptance criteria terpenuhi secara vakum: tidak ada release yang perlu dipetakan. Arah sebaliknya berlaku untuk semua baris pada §3: **setiap versi ber-tag tidak memiliki GitHub Release**. Nama release dengan demikian tidak dapat dibandingkan dengan nama tag untuk versi mana pun.

Penyebab terbukti untuk `v0.1.2` (run `46448726277`, job `141954605329`) dan `v1.0.0` (run `46577713787`, job `142405163145`): langkah "Buat rilis dengan checksum" gagal dengan `failed to run git: fatal: not a git repository (or any of the parent directories): .git`, karena job publish hanya mengunduh artifact dan menjalankan `gh release create` tanpa checkout dan tanpa penyebutan repository. Pola yang sama masih ada pada workflow saat ini (`.github/workflows/release.yml`, job publish baris 144–171: tidak ada langkah checkout, perintah pada baris 168 tanpa `--repo`), sehingga kegagalan ini dapat diprediksi berulang pada tag berikutnya bila tidak diperbaiki (A3).

## 6. Go Module Proxy dan Checksum Database

`GET /@v/list` mengembalikan tepat lima versi:

```text
v0.1.0-alpha.1
v0.1.2-rc
v0.1.2
v0.2.5
v1.0.0
```

Untuk kelima versi tersebut, `@v/<versi>.info` mengembalikan Origin VCS `https://github.com/adhitiad/gotorch` dengan `Ref: refs/tags/<versi>` dan hash commit yang sama persis dengan kolom commit pada §3, dan `@v/<versi>.mod` dapat diunduh. `sum.golang.org/lookup` mengembalikan record untuk kelima versi (hash lengkap pada Lampiran). Untuk `v1.0.0-rc`, `v0.2.0`–`v0.2.4`, dan `v0.0.0-dev`, proxy dan sumdb menjawab 404.

Identitas module konsisten di seluruh histori: `module github.com/adhitiad/gotorch` pada setiap `go.mod` yang diperiksa (termasuk Origin proxy), tanpa suffix `/v2`. Directive `go` pada semua versi terpublikasi di proxy adalah `go 1.27.4`; pada `v0.2.5.mod` terdapat pula `retract v1.0.0`. HEAD saat audit memakai `go 1.27` (berubah setelah tag `v0.2.5`).

### Pengujian perilaku `@latest` dan retract (Go 1.27.4, proxy.golang.org, sum.golang.org)

Pengujian dilakukan pada 9 Desember 2026 di modul temporer di luar repository:

- `go list -m -versions github.com/adhitiad/gotorch` → `v0.1.0-alpha.1 v0.1.2-rc v0.1.2 v0.2.5 v1.0.0`.
- `go list -m github.com/adhitiad/gotorch@latest` → `github.com/adhitiad/gotorch v1.0.0`.
- `go get github.com/adhitiad/gotorch@latest` pada modul baru → menambahkan `v1.0.0` tanpa peringatan.
- Modul yang me-require `v0.2.5`: `go list -m -u github.com/adhitiad/gotorch` → `v0.2.5 [v1.0.0]`, dan `go get -u github.com/adhitiad/gotorch` → `upgraded ... v0.2.5 => v1.0.0`.
- `go mod download -json` untuk `@v0.2.5` dan `@v1.0.0` keduanya berhasil; Origin hash cocok dengan §3; `Sum` dan `GoModSum` cocok dengan record sumdb.

Interpretasi audit, dinyatakan sebagai fakta terikat pengujian di atas (bukan generalisasi): direktif `retract v1.0.0` yang hidup di `go.mod` milik versi yang lebih rendah secara SemVer (`v0.2.5` < `v1.0.0`) tidak mengalihkan jalur `@latest`/upgrade pada toolchain dan proxy yang diuji. Konsisten dengan itu, halaman module tanpa versi di pkg.go.dev menampilkan `v1.0.0` sebagai versi terkini, sedangkan halaman eksplisit `github.com/adhitiad/gotorch@v0.2.5` tersedia (HTTP 200).

## 7. Integritas objek Git

- Inventarisasi `git cat-file --batch-all-objects`: tepat tiga tag object di seluruh object store lokal — `96484f9` (`v0.1.2-rc`), `379e228` (`v0.1.2`), `cf98d2b` (`v0.2.5`). Ketiganya annotated tag (object type `tag`) dengan tagger `adhitiad <68454354+adhitiad@users.noreply.github.com>` dan pesan satu baris `GoTorch <versi>`. Tidak ada lightweight tag di antara bukti yang ditemukan.
- `git fsck --full --strict`: tidak ada kerusakan, item hilang, atau tautan rusak; hanya objek-objek menggantung (dangling) yang wajar, termasuk kedua tag object historis di atas. `git verify-tag` untuk ketiga tag object: `error: no signature found` — tidak satu pun tag (maupun commit target `v0.2.5` yang diperiksa) memiliki signature. Tidak ditemukan kebijakan tanda tangan tag dalam dokumen repo, sehingga hal ini dicatat sebagai observasi, bukan pelanggaran.
- Ketepatan target: `v0.2.5` lokal dan remote menunjuk object yang sama (`cf98d2b` → `7db1bc2`); REST `git/refs/tags` mengembalikan tepat satu ref tersebut. Tag historis `v0.1.2-rc` dan `v0.1.2` menunjuk commit yang dikonfirmasi Origin proxy. Target `v0.1.0-alpha.1` dan `v1.0.0` dikonfirmasi Origin proxy meskipun tag object-nya tidak ada di clone ini.
- Ketidakcocokan target hanya pada identitas versi di dalam commit (kolom `Version`/`Makefile` pada §3), bukan pada hash: tidak ada bukti tag yang memuat commit yang salah secara kriptografis; yang salah adalah penempatan tag pada commit yang belum menetapkan versi tersebut.

## 8. Penilaian CHANGELOG.md

Section yang ada saat audit (HEAD): `Unreleased`, `[1.0.0] - 2026-12-01`, `[0.1.2] - 2026-11-30`.

- Tidak ada section untuk `v0.1.0-alpha.1`, `v0.1.2-rc`, maupun `v0.2.5`. Section `[1.0.0-rc]` pernah ada di commit `bb23613` lalu digantikan `[1.0.0]` pada commit tag berikutnya.
- Baris 7 menjangkarkan `Unreleased` sebagai "Work landed after `v1.0.0`", yaitu versi yang telah dinyatakan ditarik repo sendiri.
- Section `[1.0.0]` masih menyatakan "v1.0.0 is the first stable major release" (baris 81) tanpa catatan penerikan.
- Script `.github/scripts/generate-changelog.ps1` menolak ketidakcocokan `gotorch.Version` terhadap versi yang diminta, tetapi jatuh kembali (fallback) ke section `Unreleased` bila section berversi tidak ditemukan. Untuk `v0.2.5`, notes yang akan dihasilkan adalah isi `Unreleased` yang berlabel versi yang salah; kegagalan workflow A2 terjadi lebih dulu sehingga jalur ini belum pernah dijalankan pada tag tersebut.

## 9. Register anomali

Tingkat: **Kritis** = membatalkan klaim rilis saat ini atau mengarahkan konsumen ke versi yang salah. **Tinggi** = identitas/ketersediaan versi cacat. **Sedang** = risiko kebingungan atau kegagalan prosedural terbatas. **Rendah** = inkonsistensi dokumentasi. Rekomendasi di bawah adalah bahan keputusan T25.4.1 dan pekerjaan T25.4.2; audit ini tidak melaksanakannya.

### A1 — Kritis — Retract `v1.0.0` tidak efektif pada jalur `@latest`/upgrade

Bukti: `go.mod` HEAD dan `v0.2.5.mod` di proxy memuat `retract v1.0.0 // dipublikasikan sebelum waktunya; gunakan v0.2.5`, tetapi `v0.2.5` lebih rendah secara SemVer dari `v1.0.0`. Pengujian §6 menunjukkan `@latest`, `go get @latest`, dan `go get -u` dari `v0.2.5` mendarat/menaikkan ke `v1.0.0`; pkg.go.dev tanpa versi menampilkan `v1.0.0`. Risiko: konsumen baru dan peningkatan rutin diarahkan ke versi yang oleh repo sendiri dinyatakan belum waktunya dan ditarik, yang dokumennya masih mengklaim stabilitas mayor pertama. Rekomendasi untuk T25.4.1: putuskan secara eksplisit salah satu dari (a) menerbitkan versi yang lebih tinggi secara SemVer yang `go.mod`-nya me-retract `v1.0.0`, dengan pengujian `@latest` yang diulang sebagai bukti sebelum tag dipush, atau (b) menyatakan secara tertulis bahwa satu-satunya jalur aman adalah pin eksplisit dan `@latest` memang tidak aman. Apa pun pilihannya, penghapusan/pembuatan ulang tag `v1.0.0` bukan alat yang tersedia: proxy immutable dan ruleset melarang perubahan tag `v*`.

### A2 — Kritis — Tag `v0.2.5` berada pada commit yang gagal gate rilis di semua platform

Bukti: run tag-triggered `48243970740` (`release.yml`) dan `48243970687` (`publish-go-module.yml`) pada `7db1bc2` berkesimpulan `failure`. Penyebab pada log: fixture tokenizer berukuran 226 vs 243 pada Linux (`TestConformanceEndToEndChain`, `TestPythonFixtureImportsThroughRegistry`), kegagalan `gofmt.exe` di Windows (`StandardOutputEncoding`), kegagalan `TestDispatchSupportedOperationSelectsReference` pada job SIMD, dan satu tautan relatif rusak pada validasi dokumentasi (`TASK_19.md` → `../audit/TASK_19_AUDIT_T19.0.md`). Pada run `release.yml`, job release-gate, artifacts, dan publish GitHub ter-skip; pada run `publish-go-module.yml`, job permintaan proxy dan smoke-test module ikut ter-skip. Perbaikan atas penyebab-penyebab ini adalah isi T25.0–T25.3 dan mendarat setelah tag. Risiko: dokumen repo ([PUBLISHING](../public/guides/PUBLISHING.md) baris 9 dan 12, README, `TASK_25.md`) menyatakan `v0.2.5` sebagai release saat ini yang menunjuk commit CI-hijau, padahal bukti run membantahnya; ruleset immutable (§4 butir 10) membuat tag ini tidak dapat diperbaiki di tempat. Rekomendasi: biarkan tag `v0.2.5` apa adanya sebagai artefak historis yang cacat-proses; rilis perbaikan harus memakai nomor baru karena versi yang sudah terpublikasi tidak boleh dipakai ulang (PUBLISHING.md langkah 6), dipilih pada T25.4.1 dan diterbitkan pada T25.4.2 dari commit yang gate-nya hijau penuh.

### A3 — Kritis — Tidak ada GitHub Release untuk versi mana pun; job publish masih berpola sama

Bukti: §5. Dua run historis gagal tepat pada `gh release create` dengan `not a git repository`; workflow saat ini tidak memiliki checkout pada job publish dan tidak meneruskan `--repo`. Risiko: tidak ada channel GitHub untuk notes, binary, `SHA256SUMS`, `manifest.json`, atau `sbom.spdx.json` atas versi mana pun; klaim [RELEASE_ENGINEERING](../public/guides/RELEASE_ENGINEERING.md) baris 76 belum pernah terbukti oleh run mana pun. Rekomendasi T25.4.2: perbaiki job publish (checkout atau `--repo`/`GH_REPO`), lalu buktikan dengan run tag-triggered pertama yang sukses penuh sebelum menyatakan pipeline rilis berfungsi. Pembuatan release retroaktif untuk tag lama adalah keputusan T25.4.1 tersendiri dan tidak direkomendasikan audit untuk tag yang ref-nya sudah tidak ada.

### A4 — Tinggi — Dua versi terpublikasi memiliki identitas `Version` yang tidak cocok dengan nama tag

Bukti: `v0.1.0-alpha.1` → `Version = "0.0.0-dev"`; `v0.1.2-rc` → `Version = "0.1.0-alpha.1"` dan `Makefile VERSION = 0.1.0-alpha.1` (§3). Risiko: konsumen yang menanyakan versi runtime menerima jawaban yang bukan nama versinya, melanggar aturan [API_STABILITY](../public/guides/API_STABILITY.md) bahwa `gotorch.Version` harus sama dengan versi rilis; `generate-changelog.ps1` versi sekarang akan menolak kedua commit ini. Ketidakcocokan serupa dalam bentuk `Makefile` terlihat pada `v1.0.0-rc` dan `v1.0.0` (masih `0.1.2`). Rekomendasi: tidak dapat diperbaiki retroaktif (proxy immutable, tag historis hilang); nyatakan kedua versi sebagai identitas cacat dalam kebijakan hasil T25.4.1, dan pastikan pada T25.4.2 bahwa pemeriksaan `Version == tag` dan `Makefile VERSION == tag` berjalan sebelum tag dipush, bukan hanya pada jalur generate-changelog.

### A5 — Tinggi — CHANGELOG tidak menutupi histori terpublikasi dan menjangkarkan Unreleased pada versi yang ditarik

Bukti: §8. Risiko: notes rilis berikutnya akan dihasilkan dari `Unreleased` yang ditarik jangkarnya ke `v1.0.0`; pembaca section `[1.0.0]` tidak menemukan catatan penerikan di tempat yang paling mungkin dibaca. Rekomendasi T25.4.2: buat section berversi untuk rilis perbaikan berikutnya sebelum tag; tandai section `[1.0.0]` sebagai ditarik tanpa menghapus histori; tentukan di T25.4.1 apakah catatan retroaktif untuk alpha/rc/0.2.5 dibuat sebagai section changelog atau cukup dirujuk ke audit ini.

### A6 — Tinggi — Tag remote historis terhapus bertentangan dengan narasi immutable di dokumen

Bukti: §3 dan §4 butir 10. Remote hanya memiliki `v0.2.5`. Pernyataan yang kini tidak akurat: PUBLISHING.md baris 11 ("Never move, delete, or reuse a tag after publication"), MIGRATION.md baris 3 dan 67, SUPPORT_POLICY.md baris 63 ("Immutable tags remain available for audit"). Risiko: prosedur rollback dan audit yang mengandalkan keberadaan tag GitHub untuk versi pra-2026-12-07 akan gagal; mitigasinya, proxy dan sumdb tetap melayani kelima versi. Rekomendasi: audit merekomendasikan presumsi **tidak membuat ulang** tag lama — pembuatan ulang tetap menyentuh larangan pemakaian ulang versi dan tidak mengubah isi proxy — dan sebagai gantinya T25.4.1 menetapkan bahwa untuk versi pra-ruleset, record proxy/sumdb adalah arsip immutable-nya, lalu kalimat-kalimat di atas dikoreksi pada T25.4.2 agar akurat (mis. dibatasi pada tag yang diterbitkan setelah ruleset aktif).

### A7 — Sedang — `v1.0.0-rc` adalah versi commit-only yang tidak pernah terpublikasi

Bukti: §3. Risiko rendah pada substansi (tidak ada konsumen dapat memperolehnya), sedang pada kebingungan histori karena commit dan bekas section changelog-nya masih dapat ditemukan. Rekomendasi: catat sebagai tidak-pernah-diterbitkan dalam kebijakan; jangan terbitkan retroaktif.

### A8 — Sedang — Penomoran melompati `v0.2.0`–`v0.2.4` dan turun dari `v1.0.0` ke `v0.2.5`

Bukti: §3 baris `v0.2.0`–`v0.2.4` dan kronologi §4 butir 7. Penurunan nomor inilah akar mekanis A1: versi yang dimaksudkan menggantikan berada di bawah versi yang ditarik dalam urutan SemVer. Risiko: konsumen dan alat yang menyortir SemVer (termasuk `@latest`) memperlakukan `v1.0.0` sebagai yang terbaru selamanya sampai ada versi lebih tinggi. Rekomendasi T25.4.1: aturan penomoran berikutnya harus dinyatakan terhadap urutan SemVer global (bukan hanya terhadap garis minor yang sedang diklaim), termasuk larangan melompati nomor tanpa catatan changelog.

### A9 — Sedang — Default `-BaseRef` basi pada script API compatibility

Bukti: `.github/scripts/check-api-compat.ps1` baris 6 memakai default `v1.0.0`, yang tag-nya tidak lagi ada di remote, sehingga pemanggilan manual tanpa `-BaseRef` gagal me-resolve. CI tidak terdampak karena meneruskan `-BaseRef "origin/${{ github.base_ref }}"` (`.github/workflows/ci.yml` baris 78 dan 80), dan `Makefile BASE_REF` sudah `v0.2.5`. Risiko terbatas pada pemanggilan manual. Rekomendasi T25.4.2: samakan default dengan baseline hasil T25.4.1 atau wajibkan parameter.

### A10 — Rendah — Inkonsistensi status terkini di dokumen dan metadata

Bukti gabungan:

- Deskripsi About repository **saat audit** sudah sama persis dengan teks usulan pada [TASK_25.md](../internal/planning/TASK_25.md) T25.3.5 (read-back `GET /repos/adhitiad/gotorch`; `updated_at` 2026-12-09T08:30:48Z, sekitar tiga menit setelah push HEAD), sedangkan TASK_25.md dan README.md/README.id.md masih menyatakan About mengiklankan `v1.0.0` yang ditarik. Audit tidak menutup T25.3.5: penutupan membutuhkan verifikasi pemilik sesuai rumusan task-nya, dan berada di luar ruang lingkup T25.4.0.
- Konstanta `Version` pada HEAD masih `0.2.5` meskipun HEAD berada 28 commit setelah tag `v0.2.5`; `main` dengan demikian menyatakan dirinya sebagai versi yang sudah ditag.
- Directive `go` HEAD adalah `1.27`, sedangkan seluruh versi terpublikasi di proxy adalah `1.27.4`; dampaknya kecil, tetapi dua nilai ini hidup berdampingan dalam satu masa transisi.

Risiko: pembaca mengikuti status yang kedaluwarsa. Rekomendasi: sinkronkan kalimat-kalimat ini bersamaan dengan penetapan baseline pada T25.4.1/T25.4.2, termasuk keputusan eksplisit mengenai penutupan T25.3.5 berdasarkan read-back di atas.

### Hal-hal yang konsisten (bukan anomali)

- Path module `github.com/adhitiad/gotorch` konsisten pada semua `go.mod` historis, HEAD, Origin proxy, dan `go list -m`; tidak ada `/v2`.
- Tidak ada dua tag yang menunjuk commit yang sama; tidak ada tag lightweight pada bukti yang ditemukan; ketiga tag object yang tersisa adalah annotated tag dengan tagger yang sama.
- `git fsck --full --strict` bersih dari kerusakan (hanya dangling).
- `v0.1.2` dan `v1.0.0` membuktikan jalur publish-go-module (verify tiga platform + permintaan proxy) pernah berhasil penuh; kegagalan repo bukan pada jalur proxy itu sendiri melainkan pada gate commit yang ditag (A2, A4) dan pada job publish release (A3).
- Untuk `v0.2.5`, identitas tag↔remote↔commit↔`Version`↔`Makefile`↔Origin proxy↔sumdb cocok; cacatnya adalah proses verifikasi (A2), bukan identitas.

## 10. Urutan tindak lanjut yang direkomendasikan (tidak dieksekusi oleh audit ini)

Level berikutnya dipisahkan ketat dari audit:

**T25.4.1 — tetapkan kebijakan (keputusan pemilik, berbasis register §9):**

1. Baseline versi yang sah berikutnya dan nomornya, dengan memperhatikan A1 (harus lebih tinggi secara SemVer dari `v1.0.0` bila tujuan retract adalah efektivitas mekanis) dan larangan pemakaian ulang nomor (A2).
2. Nasib naratif `v1.0.0`: dipertahankan sebagai versi ditarik-bercatatan atau diberi penerus; termasuk bunyi advisori konsumen `@latest`.
3. Nasib tag historis yang hilang (A6): presumsi audit adalah tidak membuat ulang dan menetapkan proxy/sumdb sebagai arsip; keputusan akhir milik pemilik.
4. Cakupan changelog retroaktif (A5), default `BaseRef` (A9), dan penutupan T25.3.5 berdasarkan read-back A10.
5. Gate pra-tag wajib: `Version == tag`, `Makefile VERSION == tag`, section changelog untuk nomor tersebut, verifikasi native hijau pada commit yang sama, dan pengujian `@latest` pasca-tag.

**T25.4.2 — terapkan rekonsiliasi:**

1. Perbaiki job publish `release.yml` (A3) dan samakan default script (A9).
2. Mutakhirkan CHANGELOG, status dokumen, dan klaim immutable agar cocok dengan kondisi §3 (A5, A6, A10).
3. Terbitkan tag baru pada commit yang seluruh gate-nya hijau; jalankan workflow tag-triggered lengkap pada matriks native; verifikasi record proxy, sumdb, halaman pkg.go.dev, dan keberadaan GitHub Release sebagai bukti akhir — bukan sebagai asumsi.

Tidak ada langkah pada T25.4.2 yang boleh mendahului keputusan T25.4.1, dan tidak ada perubahan tag/histori yang boleh dilakukan sebelum audit ini disetujui.

## 11. Pemetaan terhadap acceptance criteria T25.4.0

- [x] **Semua tag yang ditemukan tercatat.** Lima versi terpublikasi di proxy (`v0.1.0-alpha.1`, `v0.1.2-rc`, `v0.1.2`, `v1.0.0`, `v0.2.5`), satu versi commit-only (`v1.0.0-rc`), nilai pra-rilis `0.0.0-dev`, nomor yang tidak pernah ada (`v0.2.0`–`v0.2.4`), dan tiga tag object yang tersisa di object store lokal, semuanya pada §3 dengan hash penuh.
- [x] **Setiap GitHub Release dapat dipetakan ke tag atau dinyatakan tidak memiliki tag.** Tidak ada GitHub Release sama sekali, termasuk draft (§5); sebaliknya setiap versi pada §3 dinyatakan tidak memiliki release.
- [x] **Status Go Proxy diverifikasi berdasarkan versi yang tersedia.** Listing `@v/list`, Origin `.info`, isi `.mod`, record sumdb, dan pengujian perintah Go nyata pada §6.
- [x] **Tidak ada perubahan historis yang dilakukan sebelum audit disetujui.** Metode read-only pada §2; satu-satunya artefak perubahan adalah file audit ini dan pembaruan checklist T25.4 pada [TASK_25.md](../internal/planning/TASK_25.md).
- [x] **Versi terbaru yang valid dapat diidentifikasi berdasarkan bukti, bukan asumsi.** Pemisahan tiga makna "terbaru" beserta bukti masing-masing pada §1, dengan kesimpulan bahwa tidak ada versi yang memenuhi seluruh kriteria dokumen repo sendiri.

## Lampiran — record checksum database (ringkas)

Sumber: `https://sum.golang.org/lookup/github.com/adhitiad/gotorch@<versi>`, read-back 9 Desember 2026.

| Versi | Module `h1:` | `go.mod h1:` |
| --- | --- | --- |
| `v0.1.0-alpha.1` | `h1:9MJQElyH5GG/A1BfpUjNJuKZU4f+DpNE0AxnfU9IaTE=` | `h1:2+ZbaFqjlSkrv5Jeh3/j4lb3QhV1l/sKrmuQ1CSXTvQ=` |
| `v0.1.2-rc` | `h1:wQMKlklNw6y+Z8VLLM2YiZ5U6G8WJJwmFLD+v1dkOr4=` | `h1:9U+03yBzBgULDwYZA6jUV0V/C07D8SC5mysfN6vDmBU=` |
| `v0.1.2` | `h1:gxEijksaufQivu/PkmlCSMNESMFiqOJm2dEt56BtXjc=` | `h1:9U+03yBzBgULDwYZA6jUV0V/C07D8SC5mysfN6vDmBU=` |
| `v1.0.0` | `h1:lkbSI7vHMJ5LXzu7e6Z2mswjSCAfoRZ+qNOUZGbS9OM=` | `h1:9U+03yBzBgULDwYZA6jUV0V/C07D8SC5mysfN6vDmBU=` |
| `v0.2.5` | `h1:62G3GRz2sTknoQurFRNHqkHJH3NG/0LFhfMrJBRuxss=` | `h1:kx22H2x4T2CjBSueepIz1GHE+CJv0nOH6suDg2uItmI=` |

Hash `go.mod` yang identik untuk `v0.1.2-rc`, `v0.1.2`, dan `v1.0.0` konsisten dengan `go.mod` yang tidak berubah di antara commit-commit tersebut. Run workflow yang dirujuk: `46386779468`, `46386779514`, `46448725735`, `46448726277`, `46577713787`, `46577713802`, `48243970687`, `48243970740` pada repository `adhitiad/gotorch`.
