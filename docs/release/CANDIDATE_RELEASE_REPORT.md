# Laporan Candidate Release `v0.2.7-rc.1` — T25.4.7

> **Tanggal pengujian:** 9 Desember 2026
> **Candidate:** `v0.2.7-rc.1` (prerelease) — signed annotated tag object `c5fa948ae6b3d3327a526b5dd81d059c52aa49f7` pada commit `fac2ba1be92d402f2f0411d8e8ad6d193aea9c0f`
> **Task:** T25.4.7 adalah pengujian integrasi akhir untuk [Audit](VERSION_AUDIT.md) (T25.4.0), [Kebijakan Versioning](VERSIONING.md) (T25.4.1), rekonsiliasi rilis `v0.2.6` (T25.4.2), [Signing](TAG_SIGNING.md) (T25.4.3), [Validasi workflow](RELEASE_VALIDATION.md) (T25.4.4), [Kompatibilitas platform](PLATFORM_COMPATIBILITY.md) (T25.4.5), dan [Supply chain](SUPPLY_CHAIN_SECURITY.md) (T25.4.6).
> **Checklist kanonis:** [TASK_25.md](../internal/planning/TASK_25.md) bagian T25.4.

## Keputusan

**LAYAK (GO) untuk persiapan stable `v0.2.7`** — dengan makna yang dibatasi secara eksplisit di §7: seluruh rantai candidate terbukti berjalan otomatis ujung-ke-ujung untuk pertama kalinya, termasuk pembuatan GitHub Release oleh workflow. Keputusan ini **bukan** publikasi stable: `v0.2.7` yang stabil belum ada, belum ditag, dan belum diterbitkan. Penerbitannya memerlukan langkah persiapan rilis tersendiri (commit bentuk rilis, section `[0.2.7]`, signed tag baru) di bawah persetujuan publikasi yang sama seperti rilis ini.

Tidak ditemukan blocker P0 pada pipeline candidate. Dua catatan yang tetap berlaku dan bukan blocker pipeline: (1) bahaya `@latest` yang masih menunjuk `v1.0.0` yang ditarik (anomali A1 audit) — konsumen wajib pin eksplisit, dan candidate ini secara desain tidak memperbaikinya karena nomornya berada di bawah `v1.0.0`; (2) pendaftaran public key signing pada akun GitHub sebagai *Signing key* masih langkah manual web pemilik (verifikasi CI dan independen tidak bergantung padanya).

## 1. Persiapan candidate

| Hal | Bukti |
|---|---|
| Nomor candidate | `v0.2.7-rc.1` — prerelease dari inti patch berikutnya di garis yang didukung (`v0.2.6`), dipilih karena kompatibilitas API terhadap `v0.2.6` terbukti nihil selain konstanta `Version` (§4) |
| Acceptance T25.4.0–T25.4.6 | Seluruhnya tercentang dengan bukti pada TASK_25 §6 dan dokumen release masing-masing sebelum candidate disiapkan |
| Commit yang disetujui | `fac2ba1` ("siapkan candidate rilis v0.2.7-rc.1") di `main`; CI pada commit itu hijau penuh sebelum tag dipush (Go CI `48273687607`, dokumentasi `48273687546`) |
| Konsistensi versi | `VERSION` = `gotorch.Version` = `Makefile VERSION` = `0.2.7-rc.1`; `BASE_REF` tetap `v0.2.6`; changelog memiliki section `[0.2.7-rc.1]` yang dihasilkan generator tanpa fallback |
| Tag signed | Annotated SSH-signed tag dibuat lokal, diverifikasi lokal (`git verify-tag` + script repo, exit 0), baru kemudian dipush. Nomor belum pernah dipakai (listing proxy sebelum candidate tidak memuatnya) |
| Commit yang sama di seluruh workflow | Kedua workflow berjalan pada `github.sha` = `fac2ba1…`, dan gerbang validasi membuktikannya terhadap target tag sebelum job lain berjalan; job artifacts checkout pada SHA eksplisit dari output gerbang |

Fixture polyglot diregenerasi untuk candidate (`min_runtime_version` menjadi inti `0.2.7`, satu baris manifest berubah, artefak biner identik) karena test fixture mengikatkan dirinya pada inti versi berjalan — perubahan ini bagian dari commit candidate dan terverifikasi hijau di CI-nya.

Perubahan API candidate terhadap `v0.2.6` (script `check-api-compat.ps1 -BaseRef v0.2.6`): 1 kandidat breaking dan 1 baris tambahan, keduanya semata baris konstanta `Version` (`0.2.6` → `0.2.7-rc.1`). Tidak ada permukaan API lain yang berubah.

## 2. Rantai pipeline end-to-end

| Tahap | Bukti | Hasil |
|---|---|---|
| Git tag signed | Objek `c5fa948…`, blok `BEGIN SSH SIGNATURE`, fingerprint `SHA256:kN/lPfjnopM/A4/ZGB/OH286wdW6unrx2MiWMzowAuA` | Terverifikasi lokal sebelum push |
| Signature verification | Job `Validasi release` pada workflow rilis menjalankan `verify-tag-signature.ps1` di dalamnya; job `Validate release` pada workflow publish module melakukan hal yang sama | Sukses pada kedua run |
| Source validation | Gerbang yang sama menjalankan `check-version-consistency.ps1 -Tag v0.2.7-rc.1` (tag↔`VERSION`↔konstanta↔Makefile↔module path↔urutan) plus pemeriksaan commit/branch/kebersihan/SHA | Sukses pada kedua run |
| CI testing | Workflow rilis `48274872579`: verifikasi native tiga platform, SIMD tiga platform, accelerator-contract tiga platform, validasi dokumentasi; workflow publish `48274872687`: verifikasi tiga platform | Seluruh job sukses |
| Build | Job artifacts membangun 30 binary (10 command × 3 target) dari checkout SHA eksplisit, `CGO_ENABLED=0 -trimpath -buildvcs=false` | Sukses |
| Checksum | Job artifacts memverifikasi aset terhadap manifest (`verify-release-artifacts.ps1 -VerifySourceSums -RequireReleaseNotes`) sebelum publikasi | Sukses di dalam workflow |
| SBOM | `sbom.spdx.json` SPDX 2.3 dihasilkan untuk commit candidate dan terikat pada manifest (`sbom_sha256` cocok dengan entri `SHA256SUMS`) | Ada dan terverifikasi (§5) |
| Provenance | `actions/attest-build-provenance` untuk `bin/**` dan SBOM pada job artifacts | Terverifikasi independen pada aset hasil unduhan (§5) |
| GitHub Release | Job publish membuat release secara otomatis dengan staging nama unik dan menandainya prerelease | Terbit, `prerelease=true`, 34 aset (§3) |
| Go Proxy | Job `request-proxy-index` meminta versi dari `proxy.golang.org`; smoke test instalasi pada tiga platform | Sukses; read-back independen di §4 |

## 3. Validasi GitHub Release candidate

- Release `v0.2.7-rc.1` terhubung ke tag yang benar dan commit `fac2ba1…`; status: `draft=false`, `prerelease=true`, terbit 2026-12-09T10:05:53Z. Pointer `latest` GitHub tetap menunjuk `v0.2.6`, sehingga **tidak ada publikasi stable yang tidak disengaja**.
- Release notes pada GitHub sama persis (byte-for-byte setelah normalisasi akhir baris) dengan output `generate-changelog.ps1 -Version v0.2.7-rc.1` terhadap section `[0.2.7-rc.1]` di CHANGELOG.md — notes tidak mengklaim fitur di luar deskripsi section tersebut, yang membatasi klaim candidate pada perbaikan pipeline dan menyatakan nihil perubahan API di luar konstanta versi.
- Seluruh 34 aset tersedia: 30 binary bernama unik per target, `SHA256SUMS`, `SOURCE_SHA256SUMS`, `manifest.json`, `sbom.spdx.json`.
- Checksum terverifikasi dari salinan hasil unduhan release itu sendiri: 34 file diunduh, `sha256sum -c SHA256SUMS` melaporkan 32/32 OK dan 0 FAILED.

## 4. Validasi Go Module Proxy (hasil dicatat terpisah)

Go Proxy memiliki cache dan proses indeksnya sendiri; hasil berikut adalah read-back setelah workflow publish meminta versi candidate, dicatat apa adanya:

- `@v/list` memuat `v0.2.7-rc.1` di antara versi terpublikasi sebelumnya.
- `@v/v0.2.7-rc.1.info`: Origin VCS `https://github.com/adhitiad/gotorch`, `Ref: refs/tags/v0.2.7-rc.1`, `Hash: fac2ba1be92d402f2f0411d8e8ad6d193aea9c0f` — sama persis dengan commit bertag.
- Checksum database (`sum.golang.org/lookup/...@v0.2.7-rc.1`): record hadir dengan `h1:qcSH3doGd3Ezoc/5+yZPHvCv6zTDWpZgVNSh/nkxIw=` untuk modul dan `h1:sUwCb9khym9HwlYaRhWDqnz/OXWou0Zfk1Hd1U56tfg=` untuk `go.mod` (yang terakhir sama dengan record `v0.2.6` karena `go.mod` tidak berubah selain komentar retract).
- Resolusi dan unduhan diuji pada consumer test §5, bukan hanya endpoint: `go get @v0.2.7-rc.1` berhasil dari proxy saja, source hasil unduhan di module cache memuat `VERSION` dan `gotorch.Version` yang sama-sama `0.2.7-rc.1`.
- `@latest` tetap menyelesaikan ke `v1.0.0` — perilaku yang sudah ada sebelum candidate, terdokumentasi sebagai A1, dan tidak diubah oleh candidate di bawah `v1.0.0`. Instruksi instalasi yang benar karenanya selalu memakai versi eksplisit (sebagaimana pada README dan smoke test workflow).

## 5. Bukti checksum, SBOM, dan provenance (aset candidate hasil unduhan)

Dari 34 aset yang diunduh dari GitHub Release candidate:

- `sha256sum -c SHA256SUMS`: 32/32 OK, 0 FAILED.
- `manifest.json`: `version=0.2.7-rc.1`, `tag=v0.2.7-rc.1`, `commit=fac2ba1…`, `go_version=go1.27.4`, 30 artefak masing-masing dengan `sha256` dan `bytes` yang cocok dengan file terunduh (diverifikasi juga di dalam workflow oleh job artifacts).
- `sbom.spdx.json` (hash `ced13c467128b20d69e0e62aa21d8a9aabc6f1c8ce4d6d8519eeecf18abe1612` sesuai manifest): SPDX 2.3 valid; paket `github.com/adhitiad/gotorch 0.2.7-rc.1 (MIT)`, `github.com/ebitengine/purego v0.11.3 (Apache-2.0)`, `golang.org/x/sys v0.50.0 (BSD-3-Clause)`, relasi `DESCRIBES`/`DEPENDS_ON` lengkap; namespace SBOM menunjuk commit candidate.
- Attestation: `gh attestation verify` pada binary `gotorch-linux-amd64` dan pada `sbom.spdx.json` hasil unduhan dari release — keduanya exit 0 (terverifikasi terhadap digest file dan asal workflow/commit).
- Contoh hash binary candidate: `gotorch-linux-amd64` = `98acad9820e2be93557cf4f0bb03fb323faa931ff98dad37a65f94a8137ef75d`, `gotorch-windows-amd64.exe` = `082fedcd928a24235593174e85d09af3af1ebb55be1b6a6e6ce7ced56ad31e65`. Beberapa binary candidate identik byte-per-byte dengan padanannya di `v0.2.6` (mis. `gotorch-mcp-linux-amd64`), konsisten dengan tidak adanya perubahan kode sejak rilis stabil terakhir selain konstanta versi dan perbaikan pipeline/test.

## 6. Consumer integration test

Proyek consumer terpisah dibuat di luar repository (module `example.com/consumer-rc`, tanpa `replace` ke source lokal), dipasang dari proxy publik:

```go
package main

import (
	"fmt"

	"github.com/adhitiad/gotorch"
	"github.com/adhitiad/gotorch/src/tensor"
)

func main() {
	t, err := tensor.From([]float32{1, 2, 3, 4}, 2, 2)
	if err != nil { panic(err) }
	defer t.Close()
	values, err := tensor.Read[float32](t)
	if err != nil { panic(err) }
	meta, err := t.Metadata()
	if err != nil { panic(err) }
	fmt.Println("version:", gotorch.Version)
	fmt.Println("values:", values)
	fmt.Println("shape:", meta.Shape().Dims(), "contiguous:", meta.IsContiguous())
}
```

Hasil (9 Desember 2026, `GOPROXY=https://proxy.golang.org`, `GOSUMDB=sum.golang.org`):

- `go get github.com/adhitiad/gotorch@v0.2.7-rc.1` — berhasil; resolusi dependensi menghasilkan `go.mod` consumer yang hanya me-require modul GoTorch dan `golang.org/x/sys v0.50.0` sebagai indirect.
- `go run .` mencetak `version: 0.2.7-rc.1`, `values: [1 2 3 4]`, `shape: [2 2] contiguous: true`.
- `go test .` dengan test consumer yang menegaskan `gotorch.Version == "0.2.7-rc.1"` dan read-back tensor persis — lulus.
- Isi module cache hasil unduhan proxy memuat `VERSION` dan `gotorch.Version` yang sama-sama `0.2.7-rc.1`; consumer tidak perlu mengakses source repository secara manual dalam bentuk apa pun.

## 7. Kegagalan selama candidate dan resolusinya

Tidak ada kegagalan pada run tag candidate itu sendiri — kedua workflow sukses pada percobaan pertama. Kegagalan yang ditemui pada lintasan menuju candidate, beserta resolusinya, adalah bagian dari bukti kelayakan karena semuanya terjadi **sebelum** tag candidate dibuat:

| Kejadian | Resolusi |
|---|---|
| CI commit persiapan `v0.2.6` awal gagal pada asersi `min_runtime_version` fixture (0.2.5 vs 0.2.6) | Regenerasi fixture terpaku (`d71a597`) |
| Workflow rilis `v0.2.6` gagal mengunggah aset (HTTP 422 tabrakan nama) | Staging nama unik pada workflow + penyelesaian manual rilis dari bundle teratensi; mekanisme yang sama persis kemudian terbukti otomatis pada candidate ini |
| CI setelah pengembalian `VERSION` ke bentuk dev gagal pada test yang sama (0.2.6 vs `0.2.6-dev`) | Test membandingkan inti versi runtime (`4f9ca9a`) |
| Persiapan candidate: validator lokal menolak tag sebelum commit didorong ke `origin/main` | Perilaku benar (fail-closed); setelah push, validator yang sama lulus penuh |

## 8. Keputusan readiness dan blocker

- **Blocker P0 pada pipeline candidate: tidak ada.** Seluruh acceptance criteria T25.4.7 terpenuhi dengan bukti run yang dapat diperiksa ulang pada GitHub Actions (workflow rilis `48274872579`, workflow publish `48274872687`), GitHub Release candidate, proxy, checksum database, dan consumer test.
- Item T25.5–T25.8 (lifecycle ONNX, fallback MatMul batched, verifikasi worker Rust native, review kesiapan lintas platform final) tetap terbuka dan secara eksplisit **bukan** bagian dari klaim candidate ini; kode candidate identik secara API dengan `v0.2.6` yang sudah terbit, sehingga item-item itu tidak berubah statusnya oleh candidate dan tidak menyembunyikan kegagalan pipeline apa pun.
- **Keputusan:** candidate dinyatakan **LAYAK** sebagai bukti bahwa pipeline rilis bekerja ujung-ke-ujung secara otomatis. Persiapan stable `v0.2.7` boleh dilanjutkan sebagai langkah publis tersendiri (commit bentuk rilis dari garis candidate, section `[0.2.7]`, signed tag baru, workflow penuh) di bawah persetujuan publikasi yang sama; menerbitkan stable tersebut **belum terjadi** dan tidak boleh disimpulkan dari laporan ini.
- Persetujuan publikasi yang dicatat di sini adalah persetujuan pemilik untuk menjalankan candidate `v0.2.7-rc.1` sebagai prerelease dan cara-cara otomatisnya (commit persiapan, signed tag, kedua workflow, pembuatan GitHub Release prerelease, dan permintaan ke Go proxy), yang kesemuanya telah dieksekusi dan diverifikasi di atas atas dasar instruksi tersebut.

## 9. Pemetaan acceptance criteria T25.4.7

- [x] Candidate release berhasil melewati seluruh workflow — §2, kedua run tag sukses penuh termasuk job publish otomatis.
- [x] Seluruh test dan build yang diwajibkan lulus — matriks native, SIMD, accel-contract, dokumentasi, smoke instalasi tiga platform (§2).
- [x] Candidate GitHub Release terhubung ke tag yang benar — §3 (tag, commit, prerelease, notes identik dengan section changelog).
- [x] Seluruh release assets dapat diverifikasi — 34 aset terunduh, 32/32 checksum OK (§5).
- [x] Candidate version dapat diambil melalui Go Module Proxy — listing, Origin, dan unduhan nyata (§4).
- [x] Consumer project dapat menginstal dan menggunakan GoTorch — §6 (program dan test consumer dari proxy saja).
- [x] Checksum dan provenance dapat diverifikasi secara independen — §5 (`sha256sum -c` pada salinan unduhan; `gh attestation verify`).
- [x] Tidak ada inkonsistensi versi atau target commit — gerbang validasi pada kedua workflow plus read-back proxy/notes/manifest (§2–§4).
- [x] Tidak ada blocker P0 yang belum terselesaikan — §8; item terbuka T25.5–T25.8 dinyatakan eksplisit bukan blocker pipeline candidate.
- [x] Keputusan stable release didasarkan pada bukti pengujian — §8: layak untuk persiapan stable, keputusan berdasar run candidate, bukan asumsi.
