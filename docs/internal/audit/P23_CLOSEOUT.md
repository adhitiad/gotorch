# P23 Closeout — CLI/API Examples, Fuzz/Security/Platform Tests & Compatibility Matrix

Tanggal: 2026-12-09. Scope: item terakhir P23 (P23-008) di atas
implementasi P23-001…007 yang sudah ada. Dokumen ini catatan bukti;
status tugas tetap di `TASK.md`.

## 1. CLI/API examples — sudah ada, kini diverifikasi eksekusinya

- CLI: `cmd/gotorch registry` menyediakan subcommand
  list/verify/export/import (`cmd/gotorch/registry.go`), ter-cover
  `TestRunRegistryCommands`, `TestCLIProcessRegistryWorkflow`
  (proses CLI sungguhan: export → import → dedup), dan
  `TestRunRegistryImportExportCacheWorkflow` — ketiganya dijalankan
  ulang sesi ini dan lulus.
- API: `src/registry/example_test.go` memuat `Example*` yang
  terkompilasi dan terverifikasi outputnya oleh `go test`
  (bagian dari suite paket yang hijau), dan halaman usage
  `registry` keempat bahasa mendokumentasikan kontraknya.
- Inspect bundle: `registry list/verify --format=json` ter-cover
  `TestInspect*` di `cmd/gotorch/inspect_test.go`.

## 2. Fuzz & security tests — dijalankan sesi ini

- `go test ./src/registry/ -fuzz FuzzParseRegistry -fuzztime=15s`:
  241.765 eksekusi, PASS tanpa crash.
- `FuzzParseModelManifest`: PASS pada sesi TASK_24 (965.555 eksekusi,
  15 detik) dengan target yang sama.
- Suite keamanan terarah (`TestAuthorize*`, `TestVerify*`,
  `TestImport*` termasuk path-escape dan digest-mismatch-no-publish,
  `TestRejects*`, alias/pin/GC) lulus pada sesi ini; kebijakan
  signature Ed25519 fail-closed saat `Required` ter-cover
  `verification_test.go`, dan penolakan metadata berkredensial
  ter-cover `TestRejectsDuplicateTagAliasRevisionAndCredentialMetadata`.

## 3. Platform evidence

- Native Windows AMD64: suite paket registry penuh lulus di host ini.
- Cross-build `CGO_ENABLED=0` untuk `./src/registry` dan
  `./cmd/gotorch` pada windows/amd64, linux/amd64, linux/arm64:
  lulus sesi ini.
- Native Linux AMD64/ARM64: job CI `test` pada run 48221952966
  (commit basis `2c6d159`) sukses untuk kedua arsitektur. Perubahan
  registry sesudah commit basis itu (skema 2, persistensi manifest
  saat impor) adalah murni Go portabel tanpa syscall per-platform
  baru, dan cross-build di atas memverifikasi kompilasinya; eksekusi
  native Linux atas perubahan tersebut adalah gerbang CI pada push
  berikutnya, dinyatakan apa adanya di matriks publik.

## 4. Public compatibility matrix — diperbarui dari stale

`MODEL_ARTIFACT_COMPATIBILITY.md` diperbarui pada sesi ini dari
keadaan yang sudah tertinggal di belakang implementasi:

- Baris skema v1 ditambah baris skema v2 (field interchange,
  aturan v1+field-baru ditolak) dan baris konsumsi fixture Python.
- Baris "Remote manifest import end-to-end: Unsupported (not wired)"
  dikoreksi menjadi Supported (local reference) sesuai
  `ImportRemoteManifest` + test end-to-end yang ada — baris lama
  sudah tidak benar sejak TASK_19 merangkainya.
- Provenance ditambah baris conversion report.
- Catatan kualifikasi diperbarui: status platform memakai bukti CI
  di atas, contoh CLI/API dan fuzz terarah dicatat dengan hasil
  eksekusinya.

## 5. Penutup

Dengan bukti ini P23-008 ditandai selesai: contoh CLI/API ada dan
terverifikasi, fuzz/security/platform terverifikasi pada cakupan di
atas, dan matriks kompatibilitas publik kini akurat terhadap
implementasi. Exit gate P23 (impor → verifikasi → resolve → load,
invalid gagal tertutup, sesi aktif mempertahankan referensi) sudah
menjadi perilaku paket yang teruji pada item-item sebelumnya dan
tidak diubah oleh penutupan ini.
