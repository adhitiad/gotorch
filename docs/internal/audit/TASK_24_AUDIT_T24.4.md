# Audit T24.4 — Workflow Export Python Eksternal & Fixture Ter-pin

Tanggal: 2026-12-09. Scope: implementasi T24.4 (P28-005) di atas
profil artefak T24.2 (`TASK_24_AUDIT_T24.2.md`). Status tugas tetap di
`TASK.md` dan `TASK_24.md`.

## 1. Keputusan bentuk

Workflow referensi ditempatkan di **`tools/polyglot-python-export/`**
(mengikuti preseden isolasi `tools/pytorch-benchmark` TASK_12), bukan
di dalam modul Go dan bukan sebagai dependensi build:

- Tidak ada berkas Go yang memanggil Python, dan tidak ada berkas
  Python yang diimpor jalur Go mana pun. `go build ./...` tidak
  berubah karena `tools/` tidak berisi paket Go.
- Fixture hasil generasi di-check-in di
  `src/registry/testdata/polyglot-python/` (konvensi testdata Go biasa)
  dan dikonsumsi test Go rutin. Konsumsi itulah bukti acceptance-nya,
  dan ia berjalan tanpa Python sama sekali (lihat §4).
- Produser adalah Python sungguhan dengan toolchain ter-pin, bukan
  generator Go yang meniru Python: exporter memakai PyTorch untuk
  membuat tensor dan pustaka `safetensors` 0.7.0 untuk serialisasi,
  lalu menulis manifest registry skema 2 sesuai profil T24.2.

Kontrak toolchain yang dicatat dari generasi referensi (Windows AMD64,
2026-12-09): CPython 3.14.5 (launcher `py`), PyTorch 2.12.0+cpu,
safetensors 0.7.0. `requirements.txt` di direktori yang sama mem-pin
versi yang sama. Byte fixture deterministik pada toolchain ini:
JSON ditulis dengan kunci terurut, urutan tensor terurut, tanpa nilai
wall-clock. Regenerasi ke direktori kedua menghasilkan SHA-256 yang
identik untuk ketiga berkas (`manifest.json`, `tokenizer.json`,
`weights.safetensors`) — dibandingkan langsung pada sesi ini.
Toolchain lain boleh menghasilkan byte Safetensors berbeda; digest
manifest wajib diregenerasi exporter, tidak pernah diedit tangan.

## 2. Isi workflow & batas pickle

Exporter (`export_artifact.py`) mendemonstrasikan langkah produser
secara utuh tetapi dalam skala fixture:

1. **Siapkan tensor produser** — konstanta sintetik yang exact secara
   biner (kelipatan 0.25) sebagai pengganti output training. Ini
   fixture kecil berlisensi MIT (bagian repo), bukan model terlatih;
   peringatan itu tertulis di manifest dan README.
2. **Konversi** — hanya tensor model yang diekspor ke Safetensors.
   State optimizer simulasi tidak diserialisasi sama sekali dan
   dilaporkan sebagai `conversion.dropped_fields: ["optimizer_state"]`
   di manifest, sehingga kehilangan terlihat sebelum aktivasi. Ini
   pola yang sama dengan batas TASK_11: produser tepercaya boleh
   membaca state-nya sendiri secara lokal, tetapi hanya artefak
   terdeklarasi yang melintasi batas, dan core tidak pernah
   mendeserialisasi pickle.
3. **Deskripsikan** — manifest skema 2 membawa digest+ukuran tiap
   artefak, `tensor_schemas` yang cocok dengan isi Safetensors,
   tokenizer (vocabulary digest, special tokens, ukuran kosakata),
   `operator_requirements` Gather/MatMul opset 13, lisensi MIT,
   source commit, dan provenance builder.
4. **Verifikasi sisi produser (opsional)** — `verify_artifact.py`
   memeriksa digest/ukuran, kecocokan skema vs isi Safetensors via
   `safe_open`, dan kesepakatan special tokens. Ia berdiri sendiri di
   luar jalur build/test Go.

## 3. Konsumsi Go yang terbukti

`src/registry/polyglot_fixture_test.go` mengonsumsi fixture tanpa
Python apa pun:

- manifest ter-parse dan tervalidasi; laporan konversi terlihat
  sebelum aktivasi (`dropped_fields` persisnya);
- nama/dtype/shape tiap tensor Safetensors cocok dengan
  `tensor_schemas` manifest, dan nilai float32 dibaca lewat
  `interop.ReadSafetensorsFile` dengan kesetaraan exact (tanpa
  toleransi) terhadap konstanta exporter;
- resolusi kompatibel di bawah kapabilitas yang cocok, dan mutasi
  opset 99 secara eksplisit `unsupported`;
- mutasi token khusus di luar kosakata dan dimensi negatif gagal
  validasi;
- impor registry lokal memverifikasi digest kedua artefak dan
  menerbitkan `registry-manifest.json` dengan laporan konversi utuh.

Subset yang diklaim konsumsi di sini dinyatakan persis itu:
manifest + metadata tokenizer + Safetensors F32 contiguous. Tidak ada
klaim loading sebagai model `llama` yang dapat dieksekusi, tidak ada
klaim tokenizer file fixture dapat dipakai tokenizer HF, dan tidak
ada klaim arsitektur selain nama yang dideklarasikan manifest.

## 4. Bukti verifikasi (2026-12-09, Windows AMD64, `main`)

- `py tools/polyglot-python-export/export_artifact.py --output src/registry/testdata/polyglot-python`
  — menulis fixture; `verify_artifact.py` pada direktori yang sama dan
  pada direktori regenerasi kedua: keduanya `fixture OK`, dan
  `Get-FileHash` SHA-256 ketiga berkas identik antar direktori.
- Test konsumsi Go dengan PATH dibersihkan dari Python sama sekali
  (`PATH=C:\Program Files\Go\bin;C:\Windows\System32;C:\Windows`):
  `go test ./src/registry/ -run PythonFixture -count=1 -v` — keempat
  test lulus. Ini bukti langsung bahwa jalur konsumsi tidak memanggil
  interpreter Python apa pun yang dapat dijangkau PATH.
- `go test ./src/registry/ -count=1` dan `go test ./... -count=1` —
  lulus (exit 0 suite penuh). `go vet ./src/registry/` bersih;
  `gofmt` bersih.
- `validate-docs.ps1` — lulus setelah guide polyglot diperbarui.
- Race dan cross-build tidak relevan dengan perubahan subtask ini
  (tidak ada perubahan kode non-test di luar test registry); race
  tetap gerbang CI Linux.

Catatan lingkungan yang dicatat jujur: perintah `python` polos pada
host ini hanya stub Microsoft Store; Python yang dipakai adalah
launcher `py` (CPython 3.14.5) dan pin torch/safetensors terpasang di
lingkungan pengguna host, bukan venv instalasi baru. Eksporter tidak
membutuhkan paket di luar `requirements.txt`, dan README mendokumentasikan
pembuatan venv bersih untuk mesin lain.

## Addendum — supersesi pin (instruksi pemilik, 2026-12-09)

Pin toolchain di atas disupersesi oleh instruksi pemilik: torch
2.15.0 dan safetensors 0.8.0 (CPython tetap 3.14.5), berlaku sama
untuk harness benchmark `tools/pytorch-benchmark`
(`torch==2.15.0` di requirements-nya bertukar oleh pemilik; komentar
dan README-nya diselaraskan pada review berikutnya). Regenerasi
dengan pin baru dilakukan di venv terisolasi setelah guard
`foster-oss` lulus (exit 0 untuk kedua perintah instalasi):

- Percobaan pertama gagal nyata: `save_file` safetensors 0.8.0
  mengimpor NumPy pada jalur konversi torch-nya, yang tidak ada di
  pin lama. `numpy==2.4.6` (versi lingkungan global tercatat) ditambahkan
  ke `requirements.txt` exporter dengan alasan tersebut — bukan
  perubahan diam-diam: tanpa itu exporter tidak berjalan pada pin
  baru sama sekali.
- Dengan NumPy, exporter dan verifier berjalan pada torch
  2.15.0+cpu / safetensors 0.8.0, dan ketiga berkas fixture
  (`manifest.json` BBF26E…, `tokenizer.json` C59952…,
  `weights.safetensors` FAA53E…) **byte-identik** dengan fixture
  ter-check-in dari generasi 2.12/0.7. Fixture tidak perlu ditulis
  ulang; hanya `requirements.txt` dan referensi versi pada dokumen
  hidup yang berubah.

## 5. Batas klaim

T24.4 membuktikan artefak hasil produser Python ter-pin dapat
divalidasi, di-resolve, diimpor, dan dibaca numeriknya oleh subset
GoTorch yang terdeklarasi, dengan kehilangan konversi dilaporkan
sebelum aktivasi dan tanpa Python pada waktu konsumsi. Ia tidak
membuktikan workflow training skala nyata, dukungan arsitektur
`llama` yang dapat dieksekusi dari fixture ini, adapter Rust
(T24.5), kepemilikan payload lintas proses (T24.6), atau conformance
lintas bahasa (T24.7). Fixture adalah konstanta sintetik, bukan model
terlatih, dan status manifest-nya sengaja `experimental`.
