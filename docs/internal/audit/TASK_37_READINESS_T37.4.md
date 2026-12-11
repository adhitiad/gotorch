# TASK_37 T37.4 — Release and Documentation Readiness Record

> **Status:** T37.4 selesai 2026-12-12 dengan **maintainer sign-off
> bersyarat** (§6). Penyelesaian TASK_37 mengesahkan kesiapan untuk
> *review* kesiapan rilis — bukan publikasi rilis, bukan perubahan
> versi, dan bukan tag.
> **Kanonik:** TASK.md §3.2 baris TASK_37 / TASK_37.md: T37.4 /
> Off-task: tidak ada.
> **Baseline kode:** `main` @ `c58eaf0`, working tree kotor (termasuk
> perubahan TASK_35/TASK_36 dan artefak T37 yang belum ter-commit).
> Seluruh bukti sesi ini berlabel demikian; native CI atas tree bersih
> adalah kondisi sign-off #1 (§5), bukan klaim yang sudah terjadi.

## 1. Rekonsiliasi status TASK_32–TASK_36 terhadap source, test, bukti, dan docs

| Workstream | Status kanonik (header + TASK.md §3.2 sesudah rekonsiliasi sesi ini) | Source / test / fixture | Bukti benchmark/kualifikasi | Docs publik | Konsisten? |
|---|---|---|---|---|---|
| TASK_32 | Complete (T32.0–T32.5), native CI hijau `066ef30` | `src/interop/hf_checkpoint*.go`; tier terpin env-gated; snapshot SmolLM2 terpin di luar repo | Kualifikasi lokal T32.5 + timing fase load T37.1/T37.2; forward cocok referensi PyTorch | MODEL_INTEROP (matriks + T32.5), KNOWN_LIMITATIONS | Ya |
| TASK_33 | Complete (T33.0–T33.5), native CI hijau `5fa1fee`; compiled functional-not-faster | `src/nncompile/decoder*.go`; suite paritas/KV/session sintetis | `decoder_bench_test.go`; klasifikasi tidak-lebih-cepat terdokumentasi | COMPILER, MODEL_INTEROP, KNOWN_LIMITATIONS | Ya |
| TASK_34 | Complete (T34.0–T34.5), native CI hijau `0a5a34c` + tier terpin lokal | `src/training/sft_trainer*`, `recipe_loaded*`, `cmd/sft`; fixture `t34_instruction_fixture.jsonl` | Kualifikasi T34.5; diulang T37.1 (loss 1.8833 → 1.4418, restore identik) | MODEL_INTEROP, KNOWN_LIMITATIONS | Ya |
| TASK_35 | Implemented + locally qualified (T35.0–T35.5 di working tree); **native CI belum dikonfirmasi** | `src/peft/*`, `recipe_loaded_lora*`; tier tiny CI + tier SmolLM2 env-gated | Kualifikasi T35.5; diulang T37.1 (eval 1.8833 → 1.7860, adapter 954686 B, loaded=restored) | MODEL_INTEROP, KNOWN_LIMITATIONS (keduanya menyatakan batas env-gated/eager/float32 dengan benar) | Ya, dengan kondisi CI bersih (§5.1) — anotasi baris TASK_35 di TASK.md §3.2 ditambahkan sesi ini agar tabel tidak tertinggal dari header task |
| TASK_36 | Complete menurut header task (T36.0–T36.4, Q6_K saja) dengan bukti performa lokal dirty-tree | `ggml_q6k.go`, `packed_q6k.go`, binding `gguf_packed.go`; fixture GGUF terpin di luar repo | Audit T36.0–T36.4; diulang T37.1 (packed vs dense token identik, fallback eksplisit) | MODEL_INTEROP §GGUF, PERFORMANCE_BASELINES §Q6_K (berlabel dirty-tree), KNOWN_LIMITATIONS | Ya, dengan kondisi yang sama — anotasi baris TASK_36 di TASK.md §3.2 ditambahkan sesi ini |
| TASK_37 (T37.0–T37.3) | Audit → kualifikasi E2E → benchmark kompetitif → platform, semua dirty-tree satu host dengan batas dinyatakan | Harness tertahan `tools/{pytorch,candle,burn,tensorflow,gotorch}-benchmark/`; test timing Go baru | Empat record audit T37 (lihat §7) | PERFORMANCE_BASELINES (bagian T37.2), MIGRATION (catatan baru sesi T37.3) | Ya |

Tidak ditemukan status yang mengklaim lebih dari buktinya setelah
rekonsiliasi sesi ini. Dua anotasi `TASK.md` §3.2 (TASK_35, TASK_36)
adalah satu-satunya perubahan status sesi ini, dan keduanya membawa
kualifikasi CI-pending secara eksplisit.

## 2. Pembaruan dokumentasi sesi ini

- **README.md:** tanggal review 9 → 12 Desember 2026 dengan run CI
  terkini (`48741479604`/`48741479750` pada `c58eaf0`) dan penunjuk ke
  TASK_37; koreksi basi: GGUF kini menyatakan Q6_K terdekode
  (sebelumnya "K-quant tidak terdekode"); batas HF kini mencakup tier
  SFT/LoRA terpin; status Rust worker diselaraskan ke T25.7 selesai;
  status ONNX executor diselaraskan ke T25.5/T25.6 selesai.
- **CHANGELOG.md (Unreleased):** section Added untuk hasil T37.0–T37.3
  dan harness eksternal tertahan; section Changed untuk catatan
  migrasi baru dan rekonsiliasi README. Tidak ada section berversi
  baru dibuat (itu bagian transisi versi, §4).
- **MIGRATION.md:** dua catatan baru di bagian Main branch (parameter
  baru `NewTokenEmbedding`/`NewLMHead`; penghapusan
  `SFTConfig.Packing`), melengkapi catatan penghapusan inference yang
  sudah ada — hasil re-run api-compat T37.3.
- **PERFORMANCE_BASELINES.md:** penunjuk platform T37.3 pada bagian
  T37.2 (situasi WSL2/cross-build/CI dibedakan; P24-008 tetap terbuka).
- **MODEL_INTEROP.md:** angka Q6_K pasca-fix churn generator
  diperbarui (decode 264.6ms/token, TTFT 1,081ms dari re-measurement
  T37.1) menggantikan angka pra-fix 527ms/token yang sebelumnya
  dikutip tanpa konteks fix; sisanya (matriks dukungan, compiled
  not-faster, tier env-gated) terverifikasi benar.
- **KNOWN_LIMITATIONS.md / COMPILER.md:** diverifikasi sesi ini
  memuat batas TASK_32–TASK_36 yang benar (termasuk Q6_K,
  compiled-not-faster, tier env-gated) — tidak ada teks basi sejenis
  README yang ditemukan; tidak diubah selain daftar operasi SIMD
  di KNOWN_LIMITATIONS dan CPU_COMPUTE (di bawah).
- **Daftar operasi SIMD** di README, KNOWN_LIMITATIONS.md, dan
  CPU_COMPUTE.md diselaraskan dengan `Supports()` backend saat ini
  (binary add/sub/mul/div, unary neg/relu/exp/log, reduction
  sum/mean, matmul rank-2) — sebelumnya ketiga dokumen hanya
  menyebut add/subtract/multiply. Koreksi ini ditemukan oleh audit
  ulang pasca-T37.4 dan dicatat di sana.
- **Arsitektur:** tidak ada dokumen arsitektur publik yang mengklaim
  kapabilitas di luar subset terdeklarasi di atas; tidak ada perubahan
  arsitektur yang diperkenalkan T37 (hanya test + harness terisolasi).

## 3. Konfirmasi gate TASK_25 (signed/immutable tag, checksum, SBOM, provenance, GitHub Release, Go Proxy, consumer)

Diverifikasi sesi ini terhadap rilis terakhir yang terpublikasi
(`v0.2.7`) dan terhadap mekanisme pipeline yang akan dipakai rilis
berikutnya. Gate berikut **tetap efektif** pada bukti ini:

| Gate | Bukti sesi ini | Hasil |
|---|---|---|
| Signed annotated tag | `git cat-file -t v0.2.7` = `tag` (annotated); `git -c gpg.ssh.allowedSignersFile=.github/signing-keys/allowed_signers verify-tag v0.2.7` **Good signature** untuk `68454354+adhitiad@users.noreply.github.com` dengan kunci `SHA256:kN/lPfjnopM/A4/ZGB/OH286wdW6unrx2MiWMzowAuA` — cocok dengan tabel trusted signer TAG_SIGNING.md; verifikasi yang sama juga Good untuk `v1.0.1` | Efektif dan terverifikasi lokal sesi ini |
| Immutable tag | `gh api repos/adhitiad/gotorch/rulesets` memuat ruleset `Immutable release tags` (target tag) | Efektif |
| Checksums | Aset GitHub Release v0.2.7 memuat `SHA256SUMS` dan `SOURCE_SHA256SUMS`; manifest.json merujuk keduanya | Efektif |
| SBOM | Aset `sbom.spdx.json` ada; `manifest.json` mencatat `sbom` + `sbom_sha256` | Efektif |
| Provenance | `manifest.json` (diunduh sesi ini): version/tag/commit `d26dd36…`, go_version 1.27.4, tiga target, hash per artefak | Efektif |
| GitHub Release | `gh release view v0.2.7`: nama = tag, bukan draft, bukan prerelease, 34 aset (binary 3 platform + checksum/SBOM/manifest) | Efektif |
| Go Proxy | `go list -m -versions github.com/adhitiad/gotorch` memuat sampai `v0.2.7` (versi tertarik tidak muncul pada listing ini) | Efektif |
| Consumer installation | Modul bersih di luar repo: `go get github.com/adhitiad/gotorch@v0.2.7` (exit 0, sum terdaftar), `go run .` mencetak `consumer version: 0.2.7` | Efektif |
| Version consistency (lokal/CI) | `check-version-consistency.ps1` exit 0 (`VERSION=1.0.1-dev`, BASE_REF terpasang, path modul sesuai) | Efektif |
| Supply chain (lokal) | `verify-supply-chain.ps1 -AllowDirty` exit 0 ("2 modul langsung, hash go.sum, hash lisensi dan batas impor sesuai") | Efektif pada tree sesi ini |
| Release preflight | `verify-release.ps1 -AllowDirty -PreflightOnly` exit 0 (konsistensi versi + formatting 1823 file Go) | Efektif |
| CI committed HEAD | Go CI run `48741479604` — seluruh job relevan success pada `c58eaf0` termasuk matriks native tiga platform, SIMD, accelerator contracts, OpenBLAS bench, Rust worker; Documentation run `48741479750` success. Gate api-compat skipped pada push (PR-only, sesuai catatan TASK_25) | Efektif untuk committed tree |

Gate ini memverifikasi pipeline rilis yang **sudah ada**; rilis
berikutnya tetap harus melewati pipeline yang sama end-to-end pada
commit persiapan rilisnya (VERSIONING.md §11).

## 4. Analisis versi: kandidat `v1.1.0` terhadap VERSIONING.md (transisi tidak dilakukan)

Keadaan kini (diverifikasi `check-version-consistency.ps1` exit 0):

- `VERSION` = `1.0.1-dev`, cermin `gotorch.Version` dan `Makefile`
  sama persis; `BASE_REF = v0.2.7` (rilis stabil didukung;
  sengaja tidak menunjuk tag retract-only, VERSIONING §10 langkah 5
  pengecualian).
- Direktif retract aktif di `go.mod`: `v1.0.1` (retract-only) dan
  `v1.0.0` — keduanya tertutup oleh penerus di `@latest`.
- Versi terpublikasi di proxy tidak memuat `v1.1.0` (tidak pernah
  dipakai; daftar §3).

Kandidat `v1.1.0` **memenuhi aturan urutan** bila dipilih:
precedence lebih tinggi dari `BASE_REF v0.2.7` (§5) dan lebih tinggi
dari setiap versi tertarik (`v1.0.1`/`v1.0.0`) sehingga jalur
penerus non-pengecualian §5/§9.7 berlaku — setiap `go.mod` yang
diterbitkan pada `v1.1.0` wajib membawa kembali kedua direktif
retract tersebut; major 1 mempertahankan path modul tanpa suffix
(§6); tidak ada metadata build yang diizinkan (§2). Lintasan
transisi yang sah menurut §10 adalah: seleksi formal target →
`VERSION` inti development `1.1.0-dev` (+ cermin) → commit persiapan
rilis (`1.1.0` + section CHANGELOG `[1.1.0]` yang wajib ada **sebelum**
tag, §8) → gate hijau pada commit itu → signed annotated tag →
read-back proxy/Release → naikkan `BASE_REF`.

**Transisi itu tidak dilakukan di T37.4.** Alasan yang dicatat:
seleksi `v1.1.0` sebagai target rilis adalah keputusan maintainer
terpisah (diusulkan provisional di seluruh backlog TASK_32–37, belum
ditetapkan dalam sesi ini), dan sign-off sesi ini adalah sign-off
bersyarat yang secara eksplisit menempatkan transisi versi sebagai
langkah terpisah (§5, §6). Mengubah `VERSION`/`gotorch.Version`/
`Makefile` tanpa seleksi itu akan memalsukan keadaan development
yang sah menurut §10.

## 5. Kondisi residual sign-off (wajib sebelum publikasi apa pun)

1. **Native CI tree bersih.** Perubahan dirty-tree (TASK_35/36, T37,
   dan pekerjaan sesi lain yang belum ter-commit) harus masuk
   commit bersih atas instruksi eksplisit pemilik, lalu seluruh
   matrix native CI hijau pada commit itu — termasuk gate
   api-compat pada PR. Sampai itu terjadi, bukti T37.1–T37.3 adalah
   bukti lokal dirty-tree.
2. **Angka publishable.** Angka T37.2 tetap interim sampai diregenerasi
   pada tree bersih; kutipan publik apa pun harus membawa label itu
   atau menunggu regenerasi.
3. **Transisi versi terpisah.** Langkah §4 dilakukan sebagai reviewed
   change tersendiri atas seleksi formal maintainer; tidak ada tag
   yang dibuat oleh TASK_37.
4. **Gate di luar T37 tetap terbuka.** TASK_20/P24-008 (benchmark
   komparatif lintas platform penuh), TASK_31 (multi-host fisik),
   dan kualifikasi perangkat fisik GPU/TPU/NPU bukan bagian dari
   sign-off ini dan tidak tertutup olehnya.

## 6. Maintainer sign-off

Pemilik repository/maintainer memberikan **sign-off bersyarat** atas
readiness assessment TASK_37 pada 2026-12-12, melalui keputusan
eksplisit dalam sesi ini ("Sign-off bersyarat (Recommended)"), dengan
bukti lengkap sesi ini di mejanya: record T37.0 (audit cakupan), T37.1
(kualifikasi E2E termasuk tier terpin), T37.2 (benchmark kompetitif
tertahan lima framework), T37.3 (kualifikasi platform + api-compat),
dan verifikasi gate §3 dokumen ini.

Makna sign-off ini, persis: assessment T37.0–T37.4 dianggap lengkap
dan cukup untuk melangkah ke review kesiapan rilis; syarat §5
berlaku penuh sebelum publikasi; sign-off ini **bukan** izin untuk
membuat tag, mengubah versi, atau menerbitkan rilis, dan bukan
penutupan gate TASK_20/TASK_31 mana pun.

## 7. Pemetaan exit criteria TASK_37 §5

| Exit criterion | Bukti |
|---|---|
| Workflow model-loading/inference/training/adapter/terkuantisasi lulus uji end-to-end | T37.1 qualification record (semua tier, gerbang token identik) |
| Data benchmark reproducible, comparable, machine-readable, metadata lengkap | T37.2 audit §1/§8 (harness + JSON tertahan, env per record, label dirty-tree) |
| Batas correctness/numerik terdokumentasi di samping performa | T37.2 §7 + gerbang correctness per harness; T37.1 §3 batas per butir |
| Klaim platform cocok dengan verifikasi native, bukan asumsi cross-build | T37.3 record §1/§4 (native vs WSL2 vs cross-build vs CI dibedakan per baris) |
| Readiness hanya disetujui setelah gate immutable release + supply-chain TASK_25 terverifikasi | Dokumen ini §3 (signed/annotated tag, ruleset immutable, checksum, SBOM, provenance, GitHub Release, proxy, consumer) + §6 sign-off bersyarat |

## 8. Verifikasi sesi T37.4

- `check-version-consistency.ps1` exit 0; `verify-supply-chain.ps1
  -AllowDirty` exit 0; `verify-release.ps1 -AllowDirty -PreflightOnly`
  exit 0.
- `gh release view v0.2.7`, `gh api rulesets`, `go list -m -versions`,
  consumer modul bersih `@v0.2.7`, unduhan `manifest.json`,
  `git -c gpg.ssh.allowedSignersFile=.github/signing-keys/allowed_signers verify-tag v0.2.7`
  dan `v1.0.1` (keduanya Good signature) — semua
  seperti §3.
- `go vet ./src/interop` exit 0 (test timing T37.2) dan formatting
  repo lulus dalam preflight rilis (1823 file).
- Validator dokumentasi repo dijalankan setelah edit sesi ini.
- Tidak ada commit/push/tag yang dibuat sesi T37.4.
