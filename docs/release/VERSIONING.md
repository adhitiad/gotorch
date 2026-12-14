# Kebijakan Versioning GoTorch — T25.4.1

> **Status:** Ditetapkan 9 Desember 2026 sebagai hasil T25.4.1, berdasarkan bukti [Audit Histori Versi](VERSION_AUDIT.md) (T25.4.0).
> **Checklist kanonis:** [TASK_25.md](../internal/planning/TASK_25.md) bagian T25.4.
> **Dokumen terkait:** [API_STABILITY.md](../public/guides/API_STABILITY.md) (semantik kompatibilitas API), [PUBLISHING.md](../public/guides/PUBLISHING.md) (prosedur publikasi), [RELEASE_ENGINEERING.md](../public/guides/RELEASE_ENGINEERING.md) (pipeline rilis), [CHANGELOG.md](../../CHANGELOG.md).

Dokumen ini adalah kebijakan **identitas versi**: dari mana nomor versi berasal, komponen mana yang harus selalu sepakat, dan aturan yang divalidasi otomatis. Klasifikasi perubahan API (breaking/kompatibel) tetap mengikuti API_STABILITY.md; bila keduanya tampak bertentangan, dokumen ini menang untuk soal identitas dan urutan versi, API_STABILITY menang untuk soal kelas kompatibilitas sebuah perubahan.

## 1. Satu sumber kebenaran: file `VERSION`

File `VERSION` di root repository adalah **satu-satunya sumber kebenaran** nomor versi proyek. Setiap komponen lain adalah cerminan yang divalidasi terhadapnya, atau identitas turunan yang dihasilkan darinya:

| Komponen | Fungsi | Hubungan ke `VERSION` |
| --- | --- | --- |
| `VERSION` | Sumber kebenaran versi proyek | Satu baris teks, tanpa prefix `v` (§2) |
| `gotorch.Version` (`gotorch.go`) | Nilai versi Go yang dibaca runtime dan CLI | Konstanta cermin; wajib sama persis dengan isi `VERSION` |
| `Makefile` (`VERSION ?=`) | Input target rilis lokal | Nilai default wajib sama persis dengan isi `VERSION` |
| `Makefile` (`BASE_REF ?=`) | Tag rilis terakhir yang didukung, baseline API-compatibility | Konsep berbeda dari `VERSION` (§5); wajib tag SemVer valid dan intinya tidak melampaui inti `VERSION` |
| Git tag | Identitas immutable sebuah rilis | `v` + isi `VERSION` pada commit persiapan rilis, tanpa pernah dipindah (§7) |
| `CHANGELOG.md` | Riwayat perubahan per versi | Section `[X.Y.Z]` wajib ada sebelum tag rilis dibuat (§8) |
| GitHub Release | Distribusi release notes dan artefak | Wajib ada, bernama sama dengan tag, untuk setiap tag rilis (§7) |
| `go.mod` | Identitas module dan kompatibilitas major version | Direktif `module` wajib sesuai major `VERSION` (§6). `go.mod` **tidak memiliki field versi rilis** dan bukan sumber kebenaran versi; direktif `retract` di dalamnya adalah pernyataan kebijakan, bukan identitas |
| Go Proxy (`proxy.golang.org`) | Distribusi module berdasarkan tag | Mengambil versi dari tag/module path, **bukan** dari `gotorch.Version`; nilai konstanta yang tidak cocok dengan tag tidak akan mengubah versi yang didistribusikan proxy |

Konsekuensi langsungnya: mengubah nomor versi proyek berarti mengubah `VERSION` terlebih dahulu, lalu menyamakan cerminannya (`gotorch.go`, `Makefile`) dalam commit yang sama. Mengubah konstanta saja, atau tag saja, adalah drift yang oleh validasi §9 akan ditolak.

### Alternatif yang ditolak

- **`go:embed` + `var Version`**: menjadikan nilai Go benar-benar diturunkan dari `VERSION`, tetapi mengubah `const Version` menjadi `var` adalah breaking change API publik (konstanta tidak lagi dapat dipakai dalam konteks konstanta oleh konsumen). Biaya kompatibilitas itu tidak sebanding, karena validasi otomatis mencapai jaminan yang sama tanpa mematahkan API.
- **Code generation (`go generate`)**: menambah langkah build dan keadaan file hasil generate yang dapat tertinggal dari sumbernya; validator tetap dibutuhkan untuk mendeteksi drift, sehingga generator tidak menambah jaminan.
- **`Makefile` sebagai sumber**: terikat alat build tertentu dan nilainya dapat ditimpa variabel lingkungan (`?=`), sehingga tidak stabil sebagai identitas proyek.
- **Menurunkan versi dari Git tag saat build** (debug build info / VCS stamping): tidak tersedia pada build dari module zip di proxy, sehingga identitas runtime akan berbeda antara build dari checkout dan build dari proxy.
- **`go.mod` sebagai sumber**: memang tidak ada field versi rilis di `go.mod`; field `go` adalah versi bahasa/toolchain, bukan versi produk.

## 2. Format

Isi `VERSION` adalah satu baris:

```text
MAJOR.MINOR.PATCH[-prerelease]
```

dengan aturan SemVer 2.0.0 penuh: komponen inti tanpa nol di depan, pengidentifikasi prerelease terpisah titik, pengidentifikasi numerik tanpa nol di depan. Contoh sah: `0.2.5-dev`, `0.2.6`, `1.0.0-alpha.1`, `1.2.0-rc.2`.

Aturan format yang ditegakkan validator:

- Tanpa prefix `v` pada `VERSION` dan pada `gotorch.Version`. Prefix `v` hanya untuk Git tag.
- **Build metadata (`+...`) dilarang** dalam `VERSION`, `gotorch.Version`, dan Git tag. Metadata tambahan pada artefak (nama file, manifest build) tidak mengubah precedence dan bukan bagian identitas versi.
- Satu baris tunggal; spasi di sekitar isi ditoleransi hanya berupa newline penutup file.

Git tag rilis selalu berbentuk `v` + isi `VERSION` pada commit rilisnya: `vMAJOR.MINOR.PATCH[-prerelease]`.

## 3. Aturan bump

Klasifikasi perubahan mengikuti API_STABILITY.md. Pemetaan ke komponen versi:

| Perubahan | Komponen yang naik | Catatan |
| --- | --- | --- |
| Breaking change pada public API / kontrak kompatibilitas **setelah v1.0.0** | MAJOR | Wajib path modul `/vN` baru (§6) |
| Breaking change pada supported API **sebelum v1.0.0** (garis `v0.x` saat ini) | MINOR, PATCH direset | Mengikuti aturan garis `v0.x` di API_STABILITY.md; tidak ada jaminan kompatibilitas dalam garis `v0.x` |
| Penambahan fitur yang tetap kompatibel | MINOR, PATCH direset | |
| Perbaikan bug dan perubahan kompatibel | PATCH | |
| Iterasi prerelease pada inti yang sama | Pengidentifikasi prerelease (`-alpha.1` → `-alpha.2` → `-rc.1`) | Tanpa promise kompatibilitas; wajib dibedakan dari rilis stabil di GitHub Release (§4) |
| Perbaikan keamanan yang harus mengubah kontrak | Bump terkecil yang diizinkan kelasnya | Wajib advisory dan langkah migrasi, mengikuti API_STABILITY.md |

Setiap breaking change wajib terdokumentasi sebelum tag: entry CHANGELOG, catatan migrasi bila ada langkah migrasi, dan label/gate API-compatibility sesuai proses di API_STABILITY.md.

## 4. Development, prerelease, dan stable

| Bentuk | Contoh | Boleh ditag? | Arti |
| --- | --- | --- | --- |
| Development | `0.2.5-dev`, `<inti berikutnya>-dev` | **Tidak pernah** | Keadaan `main` di antara rilis. Pengidentifikasi prerelease tepat satu segmen `-dev`. Kebijakan ini menolak pengetagannya secara otomatis (§9) |
| Prerelease | `1.1.0-alpha.1`, `1.2.0-rc.2` | Ya, sebagai prerelease GitHub Release | Versi percobaan yang terpublikasi; tanpa promise kompatibilitas, dan urutan precedence-nya di bawah rilis stabil pada inti yang sama |
| Stable | `1.2.0` | Ya | Rilis penuh; satu-satunya bentuk yang boleh disebut "current release" oleh dokumen |

Bentuk development memakai inti `MAJOR.MINOR.PATCH` yang sama dengan rilis terakhir yang didukung sampai target rilis berikutnya ditetapkan (keadaan transisi T25.4.1, §10); sesudah target ditetapkan, inti mengikuti target tersebut dan validator tetap menolak pengetagannya sampai bentuknya diubah menjadi bentuk rilis yang tepat pada commit persiapan rilis.

## 5. Urutan dan larangan pemakaian ulang

- Nomor versi yang sudah terpublikasi **tidak boleh dipakai ulang** dalam bentuk apa pun: tidak untuk commit lain, tidak untuk rilis perbaikan dengan isi berbeda, tidak setelah tag-nya hilang dari GitHub. Record di Go Proxy dan checksum database bersifat immutable dan tetap menjadi bukti publikasi selamanya.
- Rilis baru harus **lebih besar secara precedence SemVer** dari `BASE_REF` (tag rilis terakhir yang didukung di `Makefile`). Validator menolak tag yang sama dengan atau lebih kecil dari `BASE_REF`.
- `BASE_REF` bukan "versi tertinggi yang pernah terbit". Selama `v1.0.0` berstatus ditarik (A1 pada audit), baseline yang didukung adalah `v0.2.7` (sejak penerbitan stabil tersebut; successor retract-only `v1.0.1` sengaja tidak menjadi baseline — lihat aturan penerus di bawah dan pengecualian §10); karena itu pemeriksaan terhadap `BASE_REF` adalah syarat perlu, bukan syarat cukup, untuk klaim "menggantikan semua versi sebelumnya". Bila sebuah rilis dimaksudkan menggantikan versi yang lebih tinggi yang ditarik, nomornya wajib melebihi versi yang ditarik itu — pelajaran langsung dari A1: retract dari versi yang lebih rendah secara SemVer terbukti tidak mengalihkan resolusi `@latest`. Pemeriksaan ini dilakukan pada daftar versi terpublikasi di proxy pada saat persiapan rilis dan dicatat dalam checklist rilis; efektivitasnya wajib diuji pasca-tag dengan perintah Go nyata, bukan diasumsikan.
- Aturan penerus retract yang berlaku permanen (TASK_26 T26.2/T26.3): perintah Go memuat daftar retract hanya dari `go.mod` versi `@latest` (sebelum retract dipertimbangkan). Karena itu setiap `go.mod` yang diterbitkan harus membawa kembali direktif untuk versi yang ditarik yang ingin tetap tertutup, dan versi penerus yang memuat retract harus lebih tinggi secara SemVer dari setiap versi lain yang ditariknya. Pola yang disahkan untuk `v1.0.0` adalah successor retract-only `v1.0.1` yang menarik `v1.0.0` dan dirinya sendiri, sehingga `@latest` jatuh ke rilis stabil yang didukung (`v0.2.7`); validator membedakan pola ini dari rilis stabil biasa (§9) dan `BASE_REF` tidak boleh menunjuk versi yang ditarik maupun tag retract-only.
- Melompati nomor tanpa catatan (mis. `v0.2.0`–`v0.2.4` yang tidak pernah ada) dilarang: setiap nomor dalam urutan yang dilewati wajib dijelaskan di CHANGELOG atau audit, agar daftar terpublikasi dapat direkonsiliasi tanpa celah.

## 6. Major module path

Path modul mengikuti major version rilisnya, dan validator menegakkannya terhadap major pada `VERSION`:

- MAJOR 0 atau 1: `github.com/adhitiad/gotorch` — tanpa suffix. Suffix `/v1` tidak pernah digunakan.
- MAJOR ≥ 2: `github.com/adhitiad/gotorch/v<MAJOR>` — suffix wajib sama persis dengan major rilisnya.

Perubahan path modul adalah perubahan identitas module itu sendiri: wajib mendarat sebagai commit migrasi yang dinyatakan eksplisit sebelum tag major baru dibuat, dengan catatan migrasi di CHANGELOG, dan tidak boleh dilakukan diam-diam pada commit rilis yang sama dengan bump versinya tanpa dinyatakan. Tag `v2` ke atas pada path lama adalah tidak sah dan akan ditolak validasi path modul.

## 7. Immutable tag dan GitHub Release

- Tag rilis yang sudah dipush **tidak boleh dipindah ke commit lain, dihapus, ditimpa, atau dipakai ulang**, termasuk setelah GitHub Release-nya terbit atau setelah versi dinyatakan ditarik. Penarikan versi dilakukan hanya melalui direktif `retract` pada rilis penerus (§5) dan catatan CHANGELOG/advisory — bukan dengan menghapus tag.
- Setiap tag rilis baru wajib berupa **signed annotated tag** oleh trusted signer yang terdaftar: metode SSH ed25519, daftar signer resmi, prosedur verifikasi, dan gerbang CI penolak tag tanpa signature valid atau dari signer tak dikenal diatur di [TAG_SIGNING.md](TAG_SIGNING.md). Tag historis pra-kebijakan ini tidak ditandatangani ulang dan tidak pernah diklaim terverifikasi. Gerbang workflow pertama pada setiap rilis (job `validate-release`, sebelum pengujian/build/publikasi) menegakkan format tag, kesamaan tag↔`VERSION`↔`gotorch.Version`, kesesuaian module path, signature, dan identitas target commit; lihat [RELEASE_VALIDATION.md](RELEASE_VALIDATION.md).
- Repository menegakkan ini dengan ruleset tag "Immutable release tags" (`refs/tags/v*`, larangan deletion dan non-fast-forward, tanpa bypass). Tag yang diterbitkan sebelum ruleset aktif dan kemudian hilang (A6 pada audit) tidak dibuat ulang; untuk versi-versi itu record proxy/checksum database adalah arsip immutable-nya sampai keputusan lain diambil pada T25.4.2.
- Setiap tag rilis wajib memiliki GitHub Release dengan nama yang sama dengan tag (`gh release create` memakai repo eksplisit): release object adalah bukti distribusi notes dan artefak. Kegagalan langkah publish berarti rilis **belum terjadi** secara repo, sekalipun tag dan module proxynya sudah ada — keadaan inilah yang dialami seluruh histori sampai audit T25.4.0 (A3), dan perbaikannya adalah pekerjaan T25.4.2.
- Rilis ditarik (retracted) tetap mempertahankan tag, release object lama (bila pernah ada), section CHANGELOG, dan record proxy-nya; status ditarik dinyatakan pada tempat-tempat tersebut, bukan dengan penghapusan.

## 8. CHANGELOG

- Setiap rilis wajib memiliki section `## [X.Y.Z]` (atau `[X.Y.Z-prerelease]`) di CHANGELOG.md **sebelum** tag dibuat. Tag tanpa section berversi yang sesuai dilarang.
- Section `Unreleased` adalah area penampungan perubahan yang belum dirilis; isinya menjadi section berversi pada commit persiapan rilis. Fallback generator ke `Unreleased` untuk versi yang tidak memiliki section adalah perilaku yang hanya boleh terjadi sebagai kegagalan keras pada gate rilis, bukan sebagai sumber notes yang sah.
- Section versi yang sudah terbit tidak pernah dihapus atau ditulis ulang isinya. Koreksi atas versi yang ditarik dinyatakan sebagai catatan tambahan pada section-nya (mis. "DITARIK: …"), dengan histori tetap terlihat.

## 9. Validasi otomatis

Script `.github/scripts/check-version-consistency.ps1` adalah satu-satunya pemeriksa konsistensi versi. Ia memeriksa, dan gagal dengan daftar masalah eksplisit bila salah satu tidak terpenuhi:

1. `VERSION` ada, satu baris, tanpa prefix `v`, tanpa build metadata, dan valid SemVer 2.0.0.
2. `gotorch.Version` ada dan sama persis dengan isi `VERSION`.
3. `Makefile` nilai default `VERSION ?=` sama persis dengan isi `VERSION`.
4. `Makefile` `BASE_REF ?=` berupa tag `v`-SemVer valid tanpa build metadata, dan inti versinya tidak melampaui inti `VERSION`.
5. Path `module` pada `go.mod` sesuai major `VERSION` menurut §6.
6. Bila parameter `-Tag` diberikan (jalur rilis): tag berprefix `v`, valid SemVer tanpa build metadata, sama dengan isi `VERSION`, `VERSION` **tidak** berbentuk development, dan tag lebih besar secara precedence dari `BASE_REF` (menolak pemakaian ulang nomor).
7. Direktif `retract` pada `go.mod` (tunggal, blok, dan rentang `[vA, vB]`) dapat dibaca dan versinya valid. Pada bentuk rilis, versi sumber harus lebih tinggi dari setiap versi lain yang ditarik; satu-satunya pengecualian adalah publikasi retract-only, yaitu versi sumber sama dengan versi tertinggi yang ditarik, menarik dirinya sendiri, dan tetap menarik setidaknya satu versi lebih rendah — validator mencetak pembedaan ini secara eksplisit agar publikasi retract-only tidak tertukar dengan rilis stabil.
8. Pada bentuk development, versi tertinggi yang ditarik tidak boleh berada di atas inti development; inti development harus menargetkan versi penerus (mis. `1.0.1-dev`). Keadaan lama `0.2.7-dev` dengan `retract v1.0.0` dengan demikian gagal divalidasi, persis anomali A1.
9. `BASE_REF` tidak boleh menunjuk versi yang tercakup direktif `retract` di `go.mod` mana pun yang sedang divalidasi; setelah publikasi retract-only, `BASE_REF` tetap pada rilis stabil yang didukung.

Titik pemasangan:

- Job CI `Version consistency` pada setiap push ke `main` dan pull request (`.github/workflows/ci.yml`).
- Preflight `verify-release.ps1`, sehingga seluruh jalur verifikasi native — termasuk workflow tag-triggered `release.yml` dan `publish-go-module.yml` — ikut menolak commit yang identitas versinya tidak sinkron sebelum pengujian lain berjalan.
- Test Go pada root package, `TestVersionMatchesVersionFile`, sehingga `go test` biasa pun mendeteksi drift antara konstanta dan file `VERSION`.
- Target `make version-check` untuk pemeriksaan lokal.

Keterbatasan yang dinyatakan secara eksplisit: validator bekerja offline terhadap file di tree yang diperiksa. Ia tidak dapat mengetahui daftar versi yang pernah terpublikasi di proxy dari pemeriksaan file saja; pemeriksaan "melebihi semua versi terpublikasi termasuk yang ditarik" pada §5 tetap merupakan langkah checklist persiapan rilis yang dibuktikan dengan listing proxy pada saat itu.

## 10. Keadaan transisi T25.4.1 dan siklus hidup `VERSION`

Keputusan transisi pada penetapan kebijakan ini, agar keadaan awal tidak mengklaim sesuatu yang salah:

- `VERSION` di-seed sebagai `0.2.5-dev` dan `gotorch.Version`/`Makefile` disamakan dengannya. Alasannya: HEAD berada setelah tag `v0.2.5`, sehingga bentuk development adalah deskripsi yang jujur untuk `main` (A10 pada audit), sedangkan nomor rilis berikutnya — termasuk keputusan apakah penerus `v1.0.0` harus melampauinya (§5) — secara berurutan adalah keputusan T25.4.1 tahap implementasi berikutnya di T25.4.2 dan tidak ditetapkan dalam dokumen kebijakan ini.
- `BASE_REF` tetap `v0.2.5`: rilis terakhir yang dinyatakan didukung. Nilai ini hanya berubah setelah rilis baru benar-benar terpublikasi dan terverifikasi (§11 langkah 5).

Siklus hidup normal sesudah transisi:

1. `main` berada dalam bentuk development: `VERSION = <inti target berikutnya>-dev` (atau inti rilis terakhir selama target belum ditetapkan, sesuai §4).
2. Commit persiapan rilis mengubah `VERSION` dan cerminannya menjadi bentuk rilis/prarilis yang tepat dan menambahkan section CHANGELOG berversi. Commit inilah satu-satunya commit yang boleh ditag.
3. Gate rilis hijau penuh pada commit tersebut di ketiga platform native, barulah tag `v<isi VERSION>` dibuat dan dipush.
4. Workflow tag-triggered selesai: GitHub Release terbit, proxy dan checksum database memiliki record, efektivitas retract (bila ada) diuji dengan perintah Go nyata.
5. Commit berikutnya setelah publikasi terverifikasi: `BASE_REF` dinaikkan ke tag yang baru terbit dan `VERSION` dikembalikan ke bentuk development untuk siklus berikutnya. Selama jeda antara langkah 3 dan 5, `main` yang menunjuk commit rilis adalah keadaan yang sah dan satu-satunya keadaan di mana `VERSION` berbentuk rilis boleh berada di `main`. Pengecualian retract-only: bila tag yang terbit adalah successor yang menarik dirinya sendiri (TASK_26), `BASE_REF` **tidak** dinaikkan ke tag tersebut — ia tetap menunjuk rilis stabil yang didukung sebelumnya — dan `VERSION` kembali ke bentuk development dengan inti yang sama dengan successor retract-only tersebut (mis. `1.0.1-dev`) sampai target yang didukung berikutnya ditetapkan; target itu harus lebih tinggi dari successor agar pemeriksaan development §9 lolos, karena direktif retract tetap dibawa oleh setiap `go.mod` yang diterbitkan sesudahnya (§5).

## 11. Prosedur ringkas persiapan rilis

Prosedur publikasi lengkap tetap di PUBLISHING.md dan RELEASE_ENGINEERING.md. Langkah yang berkaitan langsung dengan kebijakan ini:

1. Tetapkan nomor target dan kelas perubahannya (API_STABILITY.md). Pastikan nomornya belum pernah terpublikasi (periksa listing proxy) dan lebih besar dari `BASE_REF`; bila dimaksudkan menggantikan versi tertarik yang lebih tinggi, pastikan juga melampauinya (§5).
2. Pada commit persiapan rilis: ubah `VERSION` ke bentuk rilis yang tepat, samakan `gotorch.go` dan `Makefile`, tulis section CHANGELOG berversi, dan lakukan migrasi path modul bila major ≥ 2 (§6).
3. Jalankan `check-version-consistency.ps1 -Tag v<n>` dan seluruh gate wajib; perbaiki drift di commit yang sama, jangan pernah memperbaikinya dengan memindah tag.
4. Push tag `v<n>` dari commit persiapan itu saja. Jangan push tag dari commit lain mana pun.
5. Read-back bukti: GitHub Release ada dan bernama `v<n>`, `@v/list` proxy memuat `v<n>` dengan Origin yang sama, record sumdb ada, pkg.go.dev dapat membuka `v<n>`, dan perilaku `@latest` sesuai maksud rilis. Baru sesudah itu naikkan `BASE_REF` dan kembalikan `VERSION` ke bentuk development (§10 langkah 5; kecuali publikasi retract-only, di mana `BASE_REF` tidak dinaikkan ke tag yang ditarik itu dan perilaku `@latest` wajib dibuktikan menyelesaikan ke rilis stabil yang didukung).

## 12. Pemetaan terhadap acceptance criteria T25.4.1

- [x] Kebijakan SemVer tersedia di `docs/release/VERSIONING.md` — dokumen ini.
- [x] `VERSION` ditetapkan sebagai sumber kebenaran — §1, file `VERSION` di root repository.
- [x] Nilai versi pada kode Go diturunkan atau divalidasi terhadap `VERSION` — divalidasi: konstanta `gotorch.Version` wajib sama persis dengan `VERSION`, ditegakkan script §9 dan `TestVersionMatchesVersionFile`.
- [x] CI dapat mendeteksi ketidaksesuaian versi — job `Version consistency` di `ci.yml`, preflight `verify-release.ps1` pada semua jalur termasuk tag-triggered, dan test Go root package.
- [x] Kebijakan major module path terdokumentasi — §6, ditegakkan validator terhadap major `VERSION`.
- [x] Aturan immutable tag dan release terdokumentasi — §5 dan §7, termasuk larangan pemakaian ulang, larangan pemindahan tag, dan kewajiban GitHub Release untuk setiap tag.

Pekerjaan yang secara eksplisit **bukan** bagian T25.4.1 dan tetap berada di T25.4.2: penetapan nomor rilis berikutnya dan transisi `VERSION` dari bentuk development ke bentuk rilisnya, perbaikan job publish `release.yml`, sinkronisasi dokumen status yang menyebut `v0.2.5` sebagai current release, default `-BaseRef` pada `check-api-compat.ps1`, dan penerbitan tag rilis apa pun.
