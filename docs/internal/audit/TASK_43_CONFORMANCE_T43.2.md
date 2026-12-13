# TASK_43 T43.2 — Adapter and Model Conformance Record

> **Status:** T43.2 dilaksanakan 2026-12-13. Kanonik: TASK_43.md T43.2 /
> Off-task: tidak ada. Tidak ada baris matriks yang dipromosikan melewati
> bukti yang benar-benar ada: baris korpus dan migrasi baru berada di L2,
> baris TASK_41 tetap (GPTQ/AWQ/EXL2 L4, FP8/MXFP4/NVFP4 L2), dan tidak
> ada record L5/L6/L7.
> **Konteks pohon:** pengukuran sesi 2026-12-13, kemudian ter-commit ke
> `main` sebagai 353b197 dan lulus clean-tree CI (lihat TASK_43.md);
> `VerifiedAt` baris korpus mencatat `working-tree-2026-12-13`, token
> historis dari saat bukti awal dikumpulkan sebelum commit tersebut.

## 1. Lifecycle/security conformance untuk setiap adapter terdaftar

`TestT43CorpusAdapterConformance` (`src/interop/conformance_corpus_t43_test.go`)
menjalankan harness TASK_38 `runArtifactAdapterConformance` terhadap
pasangan fixture korpus T43.1 (valid + negatif) untuk ketujuh format di
registry default — SafeTensors, GGUF, native, NPY, NPZ, raw-manifest, dan
ONNX — dengan adapter yang diambil dari registry default itu sendiri
(`Lookup` per format), bukan konstruktor ad-hoc. Setiap kasus mencakup:
status registry ternormalisasi dengan bukti, inspek valid, konteks
batal, inspek/open negatif yang gagal tanpa handle, tiga siklus
open/inspect/read/graph, pembacaan tensor hilang dan batal, pembacaan
konkuren, close idempotent, dan penolakan pakai-setelah-close.

Pasangan negatif yang dipakai: safetensors `truncated`, gguf `truncated`,
native `digest-mismatch` (integritas header), npy `object-dtype`
(descriptor tidak didukung), npz `lying-uncompressed-size` (budget
dekompresi), raw `path-traversal`, onnx `malformed` (protobuf terpotong).

## 2. Paritas tensor (kunci/nama/bentuk/dtype/nilai) dan tied-weight

- `TestT43CorpusTensorParity` memverifikasi 11 tensor fixture valid
  (manifest kanonik: nama, bentuk, token dtype; lalu nilai terbaca
  eksak), termasuk NPY Fortran order yang terbaca sebagai urutan logis
  `[1 3 2 4]` dan NPY v2 f64.
- `TestT43CrossFormatLogicalParity` membuktikan nilai logis yang sama
  ([2,2] f32 {1,2,3,4}) terbaca identik dari SafeTensors, GGUF, dan
  initializer ONNX.
- `TestT43MigrationManifestParity` mencocokkan, untuk kelima record
  `migrations/*`, manifest adapter terhadap `TensorManifest` record
  konversi TASK_40 (nama/bentuk/dtype/ukuran payload), membaca setiap
  tensor, dan memverifikasi tied-weight: grup alias pada record konversi
  (fixture state-dict PyTorch: `tied0` = embed_tokens + lm_head) berisi
  tensor dengan bentuk, dtype, dan byte payload identik. File SafeTensors
  tetap menyimpan entri independen (kontainer tidak bisa meng-alias
  rentang); semantik tied hidup di record konversi.
- Native tidak mempublikasikan `TensorManifest` kanonik; paritasnya
  dinyatakan eksplisit sebagai pembacaan tensor StateDict, bukan
  manifest.

## 3. Tokenizer, assembly, inference, training — hanya pada level yang diklaim

`TestT43SupportLevelClaimsBounded` mengaudit kedua matriks bawaan:
tidak ada record di atas L4; tidak ada record L3 mandiri (assembly hanya
tersirat lewat bukti L4 quantized `TestPinnedQuantizedAssemblyForwardParity`);
baris tokenizer Qwen secara eksplisit bertuliskan `not parity-tested`;
baris tensor-level bertokenizer `n/a-tensor-level` dibatasi L2; semua
jangkar bukti terurai ke berkas/fungsi nyata
(`TestT43MatrixEvidenceAnchorsResolve`); dan bukti paritas env-gated —
`TestHuggingFaceByteLevelTokenizerPinnedParity` (SmolLM2,
`GOTORCH_SMOLLM2_TOKENIZER_JSON`) serta
`TestSmolLM2PinnedCheckpointQualification` — terverifikasi ada tetapi
sengaja tidak dikutip sebagai jangkar matriks mana pun. Test tokenizer
terpin tersebut pertama dijalankan tanpa variabel lingkungan (SKIP yang
dipertahankan), lalu **PASS tereksekusi** pada rerun W3 T43.3 setelah
snapshot terpin diunduh pada revisi immutable dan digest kedelapan
berkasnya diverifikasi (lihat record kompetitif T43.3 §7.1); test
kualifikasi checkpoint SmolLM2 juga PASS pada kesempatan yang sama.
Test GGUF tokenizer tanpa env lulus. Tidak ada adapter yang mengklaim
`Trainable`, dan tidak ada record L7.

## 4. Round-trip lintas format dengan klasifikasi eksplisit

`src/interop/roundtrip_t43_test.go` mengunci klasifikasi per format:

| Jalur | Klasifikasi | Bukti |
|---|---|---|
| SafeTensors (semua dtype writer: bool, int8/16/32/64, uint8/16/32/64, f16, bf16, f32, f64) | lossless, toleransi 0 | `TestT43SafetensorsRoundTripLossless` (perbandingan bertipe bit-identik) |
| Native StateDict | lossless, toleransi 0 | `TestT43NativeRoundTripLossless` (lewat adapter dan `StateDict()`) |
| Raw manifest (termasuk byte-order big-endian + alias tied) | lossless, toleransi 0 | `TestT43RawManifestRoundTripLossless` |
| ONNX initializer (f32/f64/i32/i64/bool/u8/f16/bf16) + graph Add f32 | lossless, toleransi 0 | `TestT43ONNXRoundTripLossless` |
| Cast eksplisit f64→f32, f32→f16, presisi integer >2^24 | lossy-cast dengan toleransi dideklarasikan (rel 1e-6; abs/rel 1e-3) | `TestT43LossyCastRoundTripClassified` (juga membuktikan tidak bit-identik) |
| Complex64 pada writer SafeTensors/encoder ONNX | unsupported (retained) | error `ErrUnsupportedDType` dalam test yang sama |
| NPY, NPZ, GGUF | no-writer-read-only | `TestT43RoundTripClassificationTable` juga gagal bila writer produksi untuk format ini muncul kelak |

Baris matriks baru yang menautkan bukti ini adalah
`CorpusCompatibilityMatrix()` (`src/interop/compatibility_matrix_corpus.go`):
7 baris format generator pada L2 (measured) + 5 baris migrasi pada L2
(reference-parity terhadap golden TASK_40). Promosi apa pun di masa depan
tetap membutuhkan bukti levelnya sendiri dan sign-off pemilik (T43.4).

## 5. Perintah verifikasi sesi ini

```powershell
go test ./src/interop -run 'TestT43' -count=1
go test ./src/interop -count=1
go test ./src/data -run TestHuggingFaceByteLevelTokenizerPinnedParity -count=1 -v   # SKIP tanpa env (dipertahankan)
```

Hasil: seluruh test T43.2 PASS; detail hasil run penuh dicatat di audit
T43.4.
