# Audit T24.1 — Matriks Tanggung Jawab Bahasa, Level Integrasi, Negosiasi & Fallback

Tanggal: 2026-12-09. Scope: implementasi T24.1 (P28-002) di atas peta
kontrak T24.0 (`TASK_24_AUDIT_T24.0.md`). Status tugas tetap di
`TASK.md` dan `TASK_24.md`.

## 1. Keputusan penempatan: paket leaf baru `src/polyglot`

Audit T24.0 §2.2/§5 (G1, G4) menyisakan dua keputusan untuk T24.1:
semantik kapabilitas kosong dan rumah kontrak kebijakan bahasa.
Keduanya diputuskan di sini:

- **Rumah kontrak adalah paket baru `src/polyglot`, hanya bergantung
  pada `src/errs`.** Alasan terdokumentasi (syarat acceptance T24.0):
  `src/registry` mengimpor `src/interop` dan `src/fleet` mengimpor
  `src/registry`. Kontrak di `src/interop` tidak dapat dirujuk dari
  lapisan registry/fleet tanpa siklus, dan `src/interop` sendiri
  mengimpor `compute`/`nn`/`transformer` yang jauh lebih berat daripada
  yang dibutuhkan kontrak kebijakan. Preseden paket leaf kontrak murni
  adalah `src/fleet` pada T23.0. Ini bukan registry, protokol, atau
  sistem backend kedua — ia hanya menyatakan kebijakan yang ditegakkan
  mekanisme existing (resolver registry, registry compute, direktori
  gateway, reconciler fleet) dan mekanisme berikutnya (T24.3).
- **Semantik kosong dibuat gagal-tertutup secara eksplisit.** Celah
  G4 pada audit T24.0: `registry.ResolveManifest` melewatkan semua
  pemeriksaan bila daftar kapabilitas runtime kosong. Untuk lapisan
  polyglot, `HostRequirements.ProtocolVersions` yang kosong adalah
  error konfigurasi (`ErrInvalidArgument`), advertisement tanpa operasi
  adalah incompatible, dan bahasa `go` pada advertisement eksternal
  adalah incompatible. Perilaku `ResolveManifest` yang lama **tidak**
  diubah oleh T24.1 (itu kontrak TASK_19 dengan testnya sendiri);
  perubahan semantiknya memerlukan keputusan terpisah di TASK_19/T24.2,
  dan audit ini mencatatnya sebagai hutang yang diketahui, bukan
  diam-diam diperbaiki atau diam-diam diwarisi.

## 2. Yang diterbitkan kontrak v1

- `ContractVersion = 1` dan `ProtocolVersion = 1`.
- `Language` tertutup (`go`/`python`/`rust`) dan `IntegrationLevel`
  tertutup (`required`/`optional`/`experimental`/`unsupported`) —
  sumbu kebutuhan integrasi, dinyatakan berbeda dari
  `interop.SupportStatus` (kematangan) agar dua kosakata itu tidak
  tertukar.
- Matriks tanggung jawab 10 area (`Responsibilities()`,
  `LookupResponsibility`, `ValidateResponsibilities`): semantik tensor,
  loading/inferensi, memori/penjadwalan/orkestrasi, kontrol
  terdistribusi, persiapan dataset, training/fine-tuning, konversi/
  ekspor artefak, kernel compute, protokol/transport adapter, dan
  orkestrasi agent/RAG. Invarian yang ditegakkan validasi pada setiap
  baris: Go tidak pernah `unsupported`, Python tidak pernah `required`,
  Rust tidak pernah `required`. Area compute dan protokol menandai
  Rust sebagai `experimental` — status yang sesuai untuk kontrak yang
  belum memiliki protokol payload (T24.3) maupun bukti benchmark
  (T24.5).
- Negosiasi (`Negotiate`): menilai `Advertisement` tak tepercaya
  terhadap `HostRequirements` tepercaya. Advertisement tidak valid,
  bahasa di luar `python`/`rust`, versi protokol tak didukung, operasi
  wajib hilang, dan operasi eksperimental tanpa izin host menghasilkan
  `NegotiationIncompatible` dengan kode alasan tertutup
  (`invalid-advertisement`, `unsupported-language`,
  `protocol-version-mismatch`, `missing-operation`,
  `experimental-operation-not-allowed`) — bukan error dan bukan
  penerimaan diam-diam. Host yang tidak valid adalah error, karena
  host adalah konfigurasi lokal pemanggil. Setiap hasil membawa
  `Fallback` eksplisit (`pure_go`/`fail_closed`) dari host, termasuk
  hasil kompatibel.
- Discovery (`Discover` + `AdvertisementSource`): penilaian independen
  per advertisement atas kebutuhan host yang sama, kemunculan pertama
  sebuah `AdapterID` yang dinilai normal dan duplikat sesudahnya
  incompatible (`duplicate-adapter-id`), hasil terurut stabil per ID,
  batas `MaxAdvertisements` menggagalkan seluruh discovery, bukan
  sebagian. Sumber advertisement adalah wiring aplikasi; paket ini
  tidak membaca lingkungan, jaringan, atau proses apa pun.

## 3. Batas yang sengaja tidak dikerjakan T24.1

- Tidak ada handshake wire, framing payload tensor, atau operasi
  request/response: milik T24.3. `OperationCapability` pada kontrak ini
  hanya nama + level; tidak ada metadata tensor (dtype/shape/layout/
  byte order) — itu milik T24.2/T24.6.
- Tidak ada registrasi adapter ke `compute.Registry`, direktori
  gateway, atau fleet: negosiasi di sini adalah keputusan murni yang
  dapat dipakai lapisan itu nanti, bukan jalur pendaftaran baru.
- Tidak ada workflow Python (T24.4) dan tidak ada keputusan subset
  Rust/`BackendKind` (T24.5). Level `experimental` pada Rust adalah
  penanda kejujuran status, bukan klaim kualifikasi.
- Tidak ada ADR baru: ADR-0016 sudah mengesahkan keputusan arsitektur
  yang diimplementasikan kontrak ini, sama seperti pola T23.0 terhadap
  ADR-0015.

## 4. Bukti verifikasi (2026-12-09, Windows AMD64, `main`)

Perintah yang dijalankan pada hasil akhir T24.1:

- `gofmt -w src/polyglot` — bersih; semua berkas sumber < 395 baris
  (terbesar `negotiation.go` 302 baris).
- `go test ./src/polyglot/ -count=1` — lulus (matriks, invarian
  penolakan delapan mutasi, negosiasi kompatibel/mismatch/hilang/
  eksperimental/bahasa, host tidak valid, clone, discovery termasuk
  duplikat, konteks batal, sumber gagal, dan batas jumlah; contoh
  `ExampleNegotiate` terverifikasi outputnya).
- `go vet ./src/polyglot/` dan `go vet ./...` — lulus tanpa temuan.
- `go test ./... -count=1` — seluruh suite lulus, termasuk
  `src/polyglot`, `src/inference`, `src/interop`, `src/registry`,
  `src/gateway`, `src/fleet`.
- `go list -deps ./src/polyglot` di dalam modul hanya
  `src/errs` dan `src/polyglot` — bukti paket leaf.
- `CGO_ENABLED=0 go build ./...` — lulus; cross-build
  `windows/amd64`, `linux/amd64`, `linux/arm64` — lulus.
- `go list -m all` — hanya modul ini, `ebitengine/purego`, dan
  `golang.org/x/sys`. Tidak ada toolchain Python atau Rust yang
  diimpor build Go mana pun.
- `powershell -File .github/scripts/validate-docs.ps1` — lulus,
  termasuk halaman usage baru di keempat bahasa dan hitungan 54 paket.
- `go test -race` tidak dijalankan: host Windows ini tidak memiliki
  kompiler C (keterbatasan yang sama seperti dicatat audit
  subsistem sebelumnya); paket ini murni deterministik tanpa
  goroutine bersama, dan race tetap gerbang CI Linux.

Item acceptance terakhir T24.1 ("lingkungan Go-only bersih dapat
build dan menjalankan jalur lokal yang didukung") dibuktikan oleh
rangkaian di atas dalam satu batasan yang dinyatakan eksplisit:
host ini sendiri mungkin memiliki Python terpasang di luar toolchain
Go, tetapi tidak ada perintah Go di atas yang memanggilnya — build
`CGO_ENABLED=0`, test suite penuh (termasuk inferensi lokal
`src/inference`), dan graf dependensi modul tidak mengandung Python
maupun Rust. Pembuktian pada mesin tanpa Python/Rust terpasang sama
sekali adalah peran CI bersih, bukan host pengembangan ini.

## 5. Batas klaim

T24.1 membuktikan kebijakan tanggung jawab/level/negosiasi/fallback
dapat dinyatakan sebagai kontrak berversi yang gagal-tertutup dan
teruji. Ia tidak membuktikan profil artefak (T24.2), protokol adapter
(T24.3), workflow Python (T24.4), adapter Rust (T24.5), batas
kepemilikan lintas proses (T24.6), atau kualifikasi conformance apa
pun (T24.7). Klaim tersebut tetap dilarang sampai subtask pemiliknya
masing-masing lulus.
