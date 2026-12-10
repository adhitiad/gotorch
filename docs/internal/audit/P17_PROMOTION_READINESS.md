# P17 Promotion Readiness — Hardware-Free Verification & Compatibility Review

Tanggal: 2026-12-09. Scope: item P17 yang dapat diverifikasi tanpa
perangkat keras fisik (P17-002, P17-004, P17-005) dan klasifikasi
jujur item yang terblokir dependensi (P17-001, P17-003, P17-006).
Dokumen ini catatan bukti internal; status tugas tetap di `TASK.md`.

## 1. Verdict dependensi: P15/P16 belum selesai, promosi belum sah

Kanonik `TASK.md` masih menandai seluruh P15-001…006 dan P16-001…006
terbuka, dan kode konsisten dengan itu:

- GPU adalah jalur referensi host-memory (`src/gpu` menjalankan
  kernel skalar atas buffer byte milik adapter); tidak ada alokasi
  memori perangkat fisik atau kernel vendor yang dieksekusi.
  `ACCELERATOR_EVIDENCE.md` menyatakan hal yang sama secara eksplisit,
  termasuk bahwa probe OpenCL Windows hanya *mendeteksi* perangkat
  dan `Available()` tetap false untuk eksekusi.
- TPU/NPU adalah adapter kontrak (discovery, deklarasi coverage,
  placement compiler) tanpa kernel apa pun.
- `KNOWN_LIMITATIONS.md` akurat: tidak ada klaim kemampuan fisik,
  tidak ada SDK vendor yang menjadi dependensi core.

Konsekuensinya, menurut exit gate P17 sendiri ("No physical
accelerator claim is made until P15/P16 evidence exists"), tidak ada
backend yang dapat dipromosikan pada sesi ini. Item berikut
dikerjakan sejauh yang dapat dibuktikan tanpa hardware; sisanya
dibiarkan terbuka dengan alasan ini, bukan ditandai selesai secara
kosmetik.

## 2. P17-002 — Hardware-free CI: SELESAI (terverifikasi)

Job CI `accel-contract` (`.github/workflows/ci.yml`) berjalan pada
matriks windows-latest/amd64, ubuntu-latest/amd64, dan
ubuntu-24.04-arm/arm64, menjalankan test kontrak bertag
`gotorch_tpu ./src/tpu`, `gotorch_npu ./src/npu`, dan
`gotorch_gpu ./src/gpu` — semuanya dinyatakan "(no hardware
required)" di definisi job. Job utama CI juga menjalankan suite
penuh tanpa tag akselerator pada ketiga platform, termasuk jalur
fallback Pure Go.

Reproduksi lokal pada host ini (Windows AMD64, tanpa SDK akselerator
terpasang sebagai bagian build):

```powershell
go test -tags gotorch_tpu ./src/tpu -count=1   # ok
go test -tags gotorch_npu ./src/npu -count=1   # ok
go test -tags gotorch_gpu ./src/gpu -count=1   # ok
```

Test yang sama pada build default (tanpa tag) juga lulus sebagai
bagian `go test ./...`, membuktikan jalur kontrak + unsupported +
fallback bekerja tanpa perangkat.

## 3. P17-004 — Build/test tiga platform tanpa SDK: SELESAI (dengan batas CI dinyatakan)

```powershell
$env:CGO_ENABLED='0'
GOOS=windows GOARCH=amd64 go build ./...
GOOS=linux   GOARCH=amd64 go build ./...
GOOS=linux   GOARCH=arm64 go build ./...
```

Ketiganya lulus pada sesi ini. Suite penuh `go test ./... -count=1`
lulus native pada Windows AMD64 di host ini. Batas bukti yang
dinyatakan: eksekusi native Linux AMD64/ARM64 adalah gerbang CI
(`.github/workflows/ci.yml`), bukan host ini — cross-build lokal
membuktikan keterkompilasian, bukan eksekusi native Linux, dan
dokumen ini tidak mengklaim lebih dari itu.

## 4. P17-005 — Review kompatibilitas API/format/build-tag/SemVer: SELESAI (temuan diperbaiki)

Matriks build-tag diverifikasi kompilasi pada sesi ini:
default (semua paket, `CGO_ENABLED=0`), `gotorch_gpu`
(`src/compute` + `src/gpu`), `gotorch_tpu`, `gotorch_npu`, dan
`gotorch_blas` (`src/compute`) — semuanya lulus.

Temuan review yang diperbaiki dalam sesi yang sama:

- **Nilai numerik `BackendRemoteProcess` tidak stabil lintas tag.**
  Ditambahkan pada T24.5 sebagai `BackendBLAS+1` pada build default
  dan `BackendGPU+1` pada build `gotorch_gpu`. Karena `BackendKind`
  muncul dalam field JSON compiler (`execution.go`,
  `kernel_contract.go`), extension (`operator.go`), dan inference
  (`backend_policy.go`), angka 4 berarti GPU pada satu build dan
  RemoteProcess pada build lain. Kini nilainya `BackendBLAS+2` = 5
  pada **kedua** konfigurasi (di build GPU itu sama dengan
  `BackendGPU+1`); nilai 4 tetap dicadangkan GPU. Test backend
  remote lulus pada kedua konfigurasi tag. Ini adalah perubahan
  nilai konstanta baru (sebelum rilis apa pun yang memuatnya), jadi
  tidak ada kompatibilitas terpublikasi yang dilanggar.

Perubahan permukaan sejak baseline v1.0.0 yang ditinjau untuk
dampak SemVer — semuanya aditif, tidak ada penghapusan atau perubahan
semantik API terpublikasi yang ditemukan:

- Paket baru `src/polyglot` dan `src/adapterproto`: API ekspor baru,
  tidak mengubah API lama.
- `compute.RemoteBackend` + `BackendRemoteProcess`: konstanta dan
  tipe baru; registry bawaan tidak berubah perilakunya.
- `registry.ModelManifest` skema 2: field baru opsional; skema 1
  tetap terbaca/divalidasi; konstanta
  `ModelManifestSchemaVersion` naik 1→2 sebagai versi saat ini yang
  didokumentasikan (konsumen yang membandingkan terhadap konstanta
  tidak terpengaruh; yang meng-hardcode angka 1 akan menolak
  manifest v2 secara eksplisit lewat parser tertutup — perilaku
  gagal-tertutup yang disengaja, dicatat di sini sebagai satu-satunya
  perubahan yang berpotensi terlihat konsumen).
- Impor registry kini menulis `registry-manifest.json` dan menunjuk
  dari `Entry.Manifest`: aditif terhadap layout direktori terbitan;
  nama berkas dipilih berbeda dari manifest bundle interop agar
  verifikasi tidak tertukar.
- `RuntimeCapabilities.MaxOperatorOpset` dan pemeriksaan fleet atas
  `OperatorRequirements`: field/bidang penilaian baru; manifest tanpa
  persyaratan operator tidak terpengaruh.

## 5. Item yang terblokir dependensi (sengaja tetap terbuka)

- **P17-001**: tidak ada backend fisik yang dipromosikan karena tidak
  ada yang memenuhi P15/P16. Matriks publik dan known limitations
  sudah menyatakan tidak ada eksekusi fisik; memperbarui matriks
  promosi sebelum ada yang dipromosikan akan menjadi klaim kosong.
  Dikerjakan ulang begitu backend pertama lolos P15-006/P16-006.
- **P17-003**: tidak ada perangkat/backend fisik yang dapat diukur.
  Host referensi memiliki GPU terintegrasi yang terdeteksi probe
  OpenCL, tetapi tidak ada jalur eksekusi fisik di kode untuk
  mengukurnya — mengumpulkan "bukti" dari jalur host-memory akan
  menjadi bukti palsu. Terblokir oleh P15-002…005.
- **P17-006**: release notes promosi tidak dapat diterbitkan sebelum
  P17-001/P17-003 ada. Tidak ada catatan rilis yang mengklaim
  dukungan akselerator fisik pada sesi ini, sejalan dengan exit gate
  bahwa v1.0.0 yang sudah terbit tidak berubah retrospektif.

## 6. Batas klaim

Dokumen ini membuktikan jalur hardware-free (kontrak, unsupported,
fallback, build tiga platform, dan kompatibilitas permukaan) dalam
keadaan sehat dan direview, sambil menyatakan dengan eksplisit bahwa
promosi fisik belum terjadi. Ia tidak membuktikan eksekusi fisik apa
pun, tidak mempromosikan backend apa pun, dan tidak mengubah klaim
rilis v1.0.0 mana pun.
