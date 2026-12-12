# Audit TASK_41 T41.6 — FP8, MXFP4, and NVFP4 Reference Decoding (Separate Track)

> **Status:** T41.6 selesai 2026-12-12 sebagai pekerjaan terpisah dari
> T41.2–T41.5. Decoder referensi Pure Go untuk FP8 E4M3FN/E5M2, MXFP4,
> dan NVFP4 terimplementasi di `src/quantization` sebagai format-format
> berbeda (tidak ada dtype FP8 generik), terdiferensial terhadap
> referensi independen, dan token storage FP8 diterima sebagai byte
> uint8. Tidak ada klaim assembly/eksekusi model untuk format-format ini,
> tidak ada kernel teroptimasi, dan NVFP4 adalah referensi dekode saja
> sesuai butir 4 T41.6.
> **Kanonik:** TASK.md: tidak ada ID Pxx untuk T41 / TASK_41.md: T41.6 /
> Off-task: tidak ada.

## 1. Spesifikasi terpin (butir 1)

| Dokumen | Pin | Diambil | Hash konten |
|---|---|---|---|
| OCP Microscaling Formats (MX) Specification v1.0 | `https://www.opencompute.org/documents/ocp-microscaling-formats-mx-v1-0-spec-final-pdf` | 2026-12-12, PDF 812.323 byte tersimpan di luar repo | SHA-256 `D195D6A36DD4A0C89064AF0C479BCAAD5C0FE29D63F628502EA6D7C4B4279421` |
| Referensi implementasi Microsoft atas spesifikasi yang sama, file `mx/formats.py` (`microsoft/microscaling@main`) | parameter format FP8/E2M1 | 2026-12-12 | SHA-256 `BB3356CAEFB5A27525C107D7E5C67A7D94947C7311AA8AE97ABEFF4F59378DF9` |
| Layout tensor checkpoint MXFP4 gpt-oss: `transformers/integrations/mxfp4.py` (`_convert_moe_packed_tensors`, `FP4_VALUES`) | nibble rendah dulu, skala E8M0 `byte-127` via ldexp, LUT E2M1 | 2026-12-12 | SHA-256 `610DFC3B50AAD5E71AB436A5976D9C36196AD0BE7D9ECF52C3DEEAAAB69FC8DE` |

Semantik yang dipin dari sumber-sumber itu:

- **FP8 E5M2**: 1/5/2 bit, bias 15, IEEE-like (Inf/NaN pada eksponen
  semua-1). **FP8 E4M3FN**: 1/4/3 bit, bias 7, emax khusus; tidak ada
  Infinity, maksimum normal 448, satu-satunya pola NaN adalah
  `1111×111` per tanda. Keduanya mendukung subnormal dan ±0.
- **MXFP4**: elemen E2M1 {0, ±0.5, ±1, ±1.5, ±2, ±3, ±4, ±6} (tidak ada
  Inf/NaN), blok 32 elemen pada dimensi terakhir, satu skala E8M0
  (2^(byte−127); byte `0xFF` adalah pola NaN terlarang OCP) per blok,
  dua elemen per byte dengan nibble rendah lebih dulu.
- **NVFP4**: elemen E2M1 yang sama, grup 16 dengan skala mikro FP8
  E4M3 per grup, lalu satu skala global float32 per tensor.

Lisensi/provenance: spesifikasi OCP adalah dokumen standar terbuka yang
dikutip untuk interoperabilitas (fakta format); kode Go, fixture, dan
tabel golden di sesi ini adalah karya asli sesi ini yang dihasilkan dari
definisi format tersebut (tidak ada kode pihak ketiga yang disalin —
file referensi hanya dibaca untuk parameter dan layout). Fixture per
varian adalah fixture byte-spesifikasi buatan tangan di test Go
(golden FP8 lengkap dihasilkan dari konversi PyTorch, §3), bukan
checkpoint pihak ketiga — memenuhi butir "checkpoint **atau fixture**"
tanpa mengunduh checkpoint MXFP4/FP8 berukuran besar yang tidak
redistributable untuk tujuan ini.

Catatan penting: tabel E2M1 di sini **sengaja tidak** memakai kembali
`FP4E2M1Values` milik FP4 blocked TASK_4 (`src/quantization/fp4.go`),
yang memperlakukan kode eksponen-3 sebagai Inf/NaN. Itu format berbeda
dengan semantik berbeda; E2M1 OCP bernilai 4 dan 6 pada kode-kode itu.
Mencampur keduanya adalah bug klasifikasi yang dicegah test LUT lengkap.

## 2. Implementasi (butir 2)

- `src/quantization/fp8.go`: `FP8Format` (`FP8E4M3FN`, `FP8E5M2`),
  `DecodeFP8ByteToFloat32` per byte, `DequantizeFP8Weight` (packed
  Uint8 + skala skalar finite tak-negatif; hasil owned, input borrowed).
- `src/quantization/mxfp4.go`: `DecodeE2M1Value`, `DecodeE8M0Scale`,
  `DequantizeMXFP4Weight` (`MXFP4Config.InFeatures` nol = eksak dari
  bentuk; positif mengizinkan grup parsial terakhir). Byte skala `0xFF`
  ditolak sebagai encoding NaN terlarang.
- `src/quantization/nvfp4.go`: `DequantizeNVFP4Weight` (grup mikro 16,
  skala global finite tak-negatif; mikro NaN mempropagasikan NaN ke
  grupnya — semantik decode yang dinyatakan dan diuji). Referensi saja:
  tidak ada assembly, tidak ada kernel, tidak ada klaim perangkat keras.

Semua bentuk/dtype/scale divalidasi sebelum alokasi hasil; overflow
jumlah elemen dicek; error tidak meninggalkan tensor hasil.

## 3. Diferensial terhadap referensi independen (butir 3)

- FP8: seluruh 256 nilai byte kedua format dibandingkan bit-per-bit
  terhadap konversi `float8_e4m3fn`/`float8_e5m2` PyTorch 2.12.0+cpu
  (tabel golden hex di `fp8_golden_test.go`, dihasilkan sesi ini dari
  library tersebut). NaN dibandingkan per kelas; ±Inf, ±0, subnormal,
  dan maksimum 448 dibandingkan eksak. Hasil: PASS penuh.
- MXFP4/NVFP4: fixture tangan dengan nilai ekspektasi hitung manual dari
  definisi format (termasuk ±0, grup parsial untuk keduanya,
  propagasi NaN mikro NVFP4), ditambah LUT E2M1 lengkap dan penolakan
  skala `0xFF`. Layout packing (nibble rendah dulu, blok per dimensi
  terakhir) mengikuti §1.
- Fuzz `FuzzDequantizeFP8MXFP4NVFP4`: PASS 20 dtk, 1.703.031 eksekusi,
  tanpa panic (termasuk payload arbitrer dan skala 0xFF).
- Storage admission: token SafeTensors `F8_E4M3`/`F8_E5M2` dan ONNX
  `FLOAT8E4M3FN`/`FLOAT8E5M2` (elem_type 17/19) kini diterima sebagai
  penyimpanan byte uint8 lewat matriks dtype (`dtype_matrix.go`) dan
  terbaca oleh reader SafeTensors/ONNX; varian lain (FNUZ, E8M0)
  tetap ditolak. Batas jujur: pada level tensor hasil baca, varian FP8
  tidak terbedakan (keduanya `uint8`) — varian hidup di metadata/format
  yang dinyatakan pemanggil ke decoder, persis desain "tanpa dtype
  FP8 generik". Bukti: `TestSafetensorsFP8StorageAdmission`,
  `TestONNXFP8ElemTypeAdmission`, pembaruan audit kompatibilitas.

## 4. Apa yang sengaja tidak dikerjakan

- Tidak ada assembly model FP8/MXFP4/NVFP4 dan tidak ada baris
  "executable" untuknya di matriks MODEL_INTEROP — level yang dicapai
  adalah readable (storage) dan decode (referensi), dinyatakan begitu.
- Tidak ada dtype FP8 generik baru; `TASK_4_DTYPE_MATRIX.md` §5
  diperbarui untuk mencatat kontrak format-spesifik ini menggantikan
  status "belum ada kontrak", dengan ketidakberadaan dtype generik
  tetap.
- NVFP4 tidak punya jalur eksekusi apa pun; menunggu bukti perangkat
  keras track opsional sesuai butir 4.

## 5. Bukti verifikasi T41.6

Host Windows AMD64, Go `go1.27.4`.
- `go test ./src/quantization/ -run 'TestDecodeFP8|TestDequantizeFP8|TestDecodeE2M1|TestDequantizeMXFP4|TestDequantizeNVFP4'` PASS,
  termasuk golden lengkap 256 nilai × 2 format.
- `go test ./src/quantization/ -fuzz=FuzzDequantizeFP8MXFP4NVFP4 -fuzztime=20s` PASS (1.703.031 eksekusi).
- `go test ./src/interop/ -run 'TestSafetensorsFP8StorageAdmission|TestONNXFP8ElemTypeAdmission|TestDTypeLookupAndValidation|TestT117PublishedUnsupportedListsMatchRegistries|TestCompatibilityAudit'` PASS.
- Suite penuh paket terkait, vet, gofmt, race subset, dan
  `validate-docs.ps1` (tanpa error terkait T41) dijalankan pada
  verifikasi akhir sesi; angka pastinya tercatat di laporan sesi.
