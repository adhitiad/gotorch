# Audit T24.2 — Profil Interchange Artefak Berversi (registry.ModelManifest skema 2)

Tanggal: 2026-12-09. Scope: implementasi T24.2 (P28-003) di atas peta
kontrak T24.0 (`TASK_24_AUDIT_T24.0.md`) dan kebijakan T24.1
(`TASK_24_AUDIT_T24.1.md`). Status tugas tetap di `TASK.md` dan
`TASK_24.md`.

## 1. Keputusan bentuk: memperluas manifest registry, bukan manifest kelima

Audit T24.0 §2.2 menemukan empat manifest yang overlap. T24.2
menyelesaikan tumpang-tindih itu dengan satu keputusan: profil
interchange kanonik adalah **`registry.ModelManifest` itu sendiri**,
diperluas secara aditif pada skema 2. Alasannya:

- Field yang diminta T24.2 secara harfiah sudah ada di manifest ini:
  arsitektur, tokenizer dasar, kuantisasi, dependensi adapter,
  lisensi, sumber (publisher/URL/commit = source revision), dan
  provenance (builder/source digest/signature). Tipe baru akan
  menduplikasi semuanya dan menciptakan masalah sinkronisasi kelima.
- Manifest inilah yang sudah melewati jalur TASK_19 end-to-end:
  parsing field-tertutup, digest per artefak, impor staging +
  verifikasi + publish atomik, signature Ed25519, dan resolusi
  `ResolveManifest`. Artefak produser eksternal cukup menghasilkan
  satu JSON ini; tidak ada kode bahasa produser yang pernah dijalankan
  GoTorch untuk memvalidasi atau menerimanya.

## 2. Perubahan skema 1 → 2

`ModelManifestSchemaVersion` menjadi 2 dan
`ModelManifestSchemaVersionV1 = 1` tetap diterima `Validate`/
`ParseModelManifest` (legacy read). Konsekuensinya eksplisit:

- Manifest v1 tanpa field baru tetap valid dan tidak pernah ditulis
  ulang versinya oleh parser.
- Manifest v1 yang membawa field interchange v2 ditolak
  (`hasInterchangeFields`), agar makna versi tidak ambigu.
- Versi selain {1, 2} ditolak dengan
  `ErrUnsupportedSerializationVersion`, seperti sebelumnya.
- Field tak dikenal pada tingkat mana pun tetap ditolak oleh parser
  `DisallowUnknownFields` — termasuk di dalam skema tensor.

Field baru (semua opsional, `omitempty`):

- `tensor_schemas`: nama, shape, dtype (kosakata format produser),
  layout (`contiguous`/`strided`/kosong). Nama unik; rank ≤
  `MaxTensorRank` (16); dimensi non-negatif; jumlah elemen diperiksa
  overflow int64 sebelum perkalian dijalankan. Skema tensor adalah
  deklarasi struktural — dukungan kombinasi format/dtype/layout tetap
  ditentukan loader TASK_11/TASK_14, bukan field ini.
- `operator_requirements`: nama, domain opsional, opset minimum.
  Pasangan domain+nama unik. Ini melengkapi `runtime.required_ops`
  versi nama-saja tanpa mengubah maknanya.
- `tokenizer.vocabulary_digest` (format `sha256:<hex>` yang sama
  seperti digest lain), `tokenizer.vocabulary_size`, dan
  `tokenizer.special_tokens` (ID unik, non-negatif, di dalam ukuran
  kosakata bila dinyatakan) — rumah kanonik untuk tiga hal yang di
  T24.0 tersebar di load manifest interop.
- `conversion`: laporan produser `{tool, source_format,
  target_format, dropped_fields, warnings}`. Daftar terurut unik agar
  laporan deterministik; field yang hilang selama konversi wajib
  tercatat di `dropped_fields`. Laporan adalah klaim produser yang
  divalidasi struktural — bukan bukti konversi benar.

Semua batas baru adalah konstanta terekspor di `model_manifest.go`
(`MaxTensorSchemas`, `MaxTensorRank`, `MaxSpecialTokens`,
`MaxOperatorRequirements`, `MaxConversionDropped`,
`MaxConversionWarnings`), mengikuti pola batas manifest yang ada.

## 3. Resolusi: opset bergabung dengan `ResolveManifest`

`RuntimeCapabilities` memperoleh `MaxOperatorOpset`. Kebutuhan
`operator_requirements` dinilai di samping `required_ops`:

- nama operator tidak didukung runtime → `unsupported` (semantik
  daftar-kosong yang sama seperti dimensi lain TASK_19);
- `opset > MaxOperatorOpset` → `unsupported`, termasuk saat
  `MaxOperatorOpset == 0` (tidak dinyatakan). Asimetri ini disengaja
  dan hanya mengenai field baru: produser yang tidak menyatakan opset
  tidak terpengaruh sama sekali, sedangkan produser yang menyatakan
  opset meminta runtime membuktikan dukungan opset itu. Ini menutup,
  untuk dimensi baru ini, celah G4 audit T24.0 tanpa mengubah semantik
  TASK_19 lama secara diam-diam.

`fleet.CapabilityReconciler` turut memeriksa nama setiap
`OperatorRequirements` terhadap `report.Operators` (pola yang sama
dengan `RequiredOps`), dan dimensi opset mengalir lewat
`ResolveManifest` dengan `MaxOperatorOpset` yang tidak diisi report —
yaitu gagal-tertutup sampai skema report fleet membawa opset. Itu
dicatat sebagai batas kini, bukan persetujuan diam-diam.

## 4. Persistensi melalui import & publication (item ke-4 T24.2)

Temuan saat implementasi: `ImportLocalManifest` dan
`ImportRemoteManifest` **tidak pernah menulis `ModelManifest` ke
disk** — `Entry.Manifest` selalu kosong dan hanya subset field yang
disalin ke `Entry`, sehingga seluruh provenance dan semua field
interchange hilang saat publish. Itu bertentangan langsung dengan
item ke-4 T24.2 ("preserve through registry import and publication").

Perbaikan minimal dalam cakupan yang sama:

- Kedua jalur impor menulis manifest hasil marshal ke
  `registry-manifest.json` (`ModelManifestFileName`) di direktori
  staging **setelah** verifikasi digest artefak dan **sebelum**
  publish atomik, lalu menunjuknya dari `Entry.Manifest`.
- Nama itu sengaja berbeda dari `model-manifest.json` milik bundle
  interop (TASK_11): verifikasi registry memperlakukan nama bundle
  secara khusus, dan mencampur dua skema dalam satu nama berkas akan
  membuat keduanya saling salah tafsir.
- Artefak produser yang path-nya bertabrakan dengan nama berkas
  manifest ditolak; manifest hasil marshal yang melebihi
  `MaxManifestFileBytes` (batas baca parser) ditolak sebelum publish.
- Kegagalan penulisan ikut jalur cleanup staging yang ada: tidak ada
  model terpublikasi parsial.

Yang sengaja **tidak** berubah: `LocalProvider` tetap tidak
menyediakan loader `ModelManifest` dari disk; `fleet.ManifestSource`
di atas registry tetap wiring aplikasi (sebagaimana sudah dinyatakan
komentar `MapManifestSource` sejak T23.2). Sekarang wiring itu
memiliki sumber persisten untuk dibaca, padahal sebelumnya tidak.

## 5. Batas butir acceptance

"Produser dapat mengekspor artefak berversi yang divalidasi dan
di-resolve GoTorch tanpa menjalankan kode bahasa produser" terpenuhi
pada lapisan manifest: JSON interchange divalidasi dan di-resolve
oleh parser/resolver Go murni, impor memverifikasi digest file yang
dihasilkan produser, dan operator/metadata tak dikenal gagal
eksplisit. Yang **tidak** diklaim T24.2: tidak ada workflow produser
Python yang sudah berjalan (itu T24.4 — sampai di sana, "produser"
adalah siapa pun yang menulis JSON skema 2), tidak ada bukti loader
mengeksekusi tensor skema yang dinyatakan untuk setiap format, dan
tidak ada perubahan semantik `ResolveManifest` untuk field lama.

## 6. Bukti verifikasi (2026-12-09, Windows AMD64, `main`)

- `go test ./src/registry/ ./src/fleet/ -count=1` — lulus, termasuk
  test baru `interchange_test.go`: round-trip v2 penuh, clone dalam,
  legacy v1 tetap valid, v1+field-baru ditolak (5 mutasi), tiga belas
  mutasi field tidak valid, field tak dikenal bersarang, resolusi
  opset tiga keadaan, dan impor lokal yang membuktikan file
  `registry-manifest.json` terpublikasi dapat di-parse kembali dengan
  field interchange, provenance, lisensi, dan digest utuh.
- `go test ./... -count=1` — seluruh suite lulus (exit 0).
- `go vet ./src/registry/ ./src/fleet/` — bersih; `gofmt` bersih;
  semua berkas sumber < 395 baris (`model_manifest_validate.go` 373
  setelah validator interchange dipindah ke
  `model_manifest_interchange.go` — alasan pemecahan berkas ini
  adalah batas baris repo, bukan kebutuhan arsitektur).
- Cross-build `CGO_ENABLED=0` windows/amd64 dan linux/arm64 untuk
  `src/registry` + `src/fleet` — lulus. (Percobaan pertama tanpa
  `CGO_ENABLED=0` gagal pada toolchain gcc host Windows yang tidak
  memiliki header lintas platform; itu kegagalan lingkungan host,
  bukan kode — pola yang sama seperti dicatat audit sebelumnya.)
- `validate-docs.ps1` — lulus setelah `MODEL_REGISTRY.md` dan
  `POLYGLOT_INTEROPERABILITY.md` diperbarui.
- Race tidak dijalankan (host tanpa kompiler C; gerbang tetap CI
  Linux).

## 7. Batas klaim

T24.2 membuktikan profil interchange berversi dapat dinyatakan,
divalidasi, di-resolve, diimpor, dan dipublikasikan oleh registry
dengan field interchange dan provenance utuh. Ia tidak membuktikan
workflow produser Python (T24.4), protokol adapter (T24.3), adapter
Rust (T24.5), kepemilikan payload lintas proses (T24.6), atau
conformance lintas bahasa (T24.7).
