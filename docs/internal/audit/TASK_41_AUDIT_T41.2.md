# Audit TASK_41 T41.2–T41.4 — Pinned Fixture Census, Reference Decoding, Registry Integration, and Model Assembly

> **Status:** T41.2, T41.3, dan T41.4 selesai 2026-12-12. Ketiga format terpin
> (audit T41.0 §3) terbukti pada levelnya masing-masing: tensor terpaket
> terbaca lewat registry kanonik, seluruh Linear terdekode dengan paritas
> terhadap bobot dasar BF16 terpin, dan model terakit menjalankan forward
> dengan argmax yang sama dengan model dasar. Tidak ada klaim di luar
> subset terpin: checkpoint sharded terkuantisasi belum didukung entry
> assembly, tidak ada kernel packed GPTQ/AWQ/EXL2, dan eksekusi adalah
> jalur dekuantisasi eksplisit ke F32.
> **Kanonik:** TASK.md: tidak ada ID Pxx untuk T41 (terkait lewat P18/TASK_14 T14.8) /
> TASK_41.md: T41.2, T41.3, T41.4 / Off-task: tidak ada.
> **Baseline kode:** `main` @ `02d0063` + pekerjaan sesi T41.0/T41.1 yang belum
> ter-commit (working tree kotor dari pekerjaan lain; file T41 disentuh sesi
> ini saja). Fixture diunduh ke direktori temp di luar repo (~2,7 GB);
> tidak ada byte fixture yang di-vendor.

## 1. Verifikasi byte terpin (gerbang audit T41.0 §6 butir 1)

SHA-256 byte terunduh cocok persis dengan pin LFS pada revisi terpin untuk
keempat file: GPTQ `44a35e86…` (459.383.592 B), AWQ `c50d807b…` (730.652.248 B),
EXL2 `169b98d8…` (563.693.276 B), base BF16 `fdf756fa…` (988.097.824 B; model
dasar dipin pada sesi ini dengan metode yang sama:
`Qwen/Qwen2.5-0.5B-Instruct` @ `7ae557604adf67be50417f59c2c2f167def9a775`,
Apache-2.0). Tidak ada pemicu NO-GO butir 1.

## 2. Sensus GPTQ dan amendemen varian (T41.2)

Sensus 794 tensor: 168 Linear terkuantisasi, masing-masing dengan
`qweight` I32 `[in/8, out]`, `qzeros` I32, `scales` F16 `[groups, out]`, dan
`g_idx` I32 — plus bias q/k/v dan tensor dense (embed F16, norms).
Dua deviasi dari subset T41.1 awal, keduanya terbukti dari nilai tensor:

1. **`qzeros` hadir pada semua Linear** (bukan absen) dengan bentuk
   `[groups, out/8]` — terpaket sepanjang **output**, bukan sepanjang grup.
   Seluruh kode terunpack bernilai 7 (= midpoint 8 − 1) pada semua lane:
   konsisten dengan `sym=true` pada config terpin.
2. **`g_idx` hadir pada semua Linear** meskipun `desc_act=false`, dengan
   nilai sekuensial murni (transisi tepat tiap 128 baris) — ekuivalen
   persis dengan grouping default.

Keputusan (scope dipilih ulang secara eksplisit, gerbang §6 butir 2):
subset GPTQ diperluas dengan varian producer kedua yang dinamai jelas —
`GPTQConfig.QzerosPackedAlongOutput` / `GPTQLinearMetadata.QzerosPackedAlongOutput`
— tanpa mengubah semantik layout lama (default false). Kontrak metadata
yang diamendemen: simetris memperbolehkan `qzeros` hadir hanya bila semua
kode relevan konstan di midpoint pada layout yang dinyatakan; `g_idx`
tanpa `desc_act` hanya diterima bila terbukti sekuensial dari nilainya.
Layout ditentukan dari bentuk tensor aktual (kedua layout tidak pernah
berbagi bentuk pada packFactor > 1) — struktural, bukan tebakan.

Paritas dekuantisasi terhadap base BF16 (3 Linear perwakilan, semua 168
terdekode): korelasi 0.985–0.991, relL2 0.13–0.17 — konsisten dengan error
kuantisasi 4-bit group-128 murni.

## 3. Sensus AWQ dan semantik channel scaling (T41.2)

Sensus 627 tensor: 168 Linear persis subset GEMM yang sudah didukung
(`qweight` `[in, out/8]`, `qzeros` `[groups, out/8]`, `scales` F16
`[groups, out]`), tanpa `g_idx`; `lm_head.weight` F16 hadir terpisah.
Dekuantisasi mentah terhadap base menunjukkan korelasi tinggi (0.89–0.99)
tetapi gain keseluruhan 0.59–0.80 — sidik jari channel scaling AWQ, bukan
tafsir lane yang salah (varian tanpa undo interleave berkorelasi ~0.25,
zero+1 selalu lebih buruk, keduanya diuji pada probe sesi).

Hipotesis terverifikasi langsung dari data checkpoint: gain per-channel
input `k_j` berkorelasi 0.995–0.999 dengan kebalikan rasio
`normAWQ_j/normBase_j` pada norm pendahulu yang benar (q/k/v →
`input_layernorm`, gate → `post_attention_layernorm`). Artinya bobot AWQ
tersimpan adalah `W·s` dan norm pendahulunya di checkpoint adalah
`normBase/s` — perbandingan yang benar adalah bentuk ter-fold
(got·rasio-norm), yang dipakai test kualifikasi: corr 0.968 (q_proj layer0,
relL2 0.258) dan 0.995 (gate_proj layer23, relL2 0.104). `down_proj`
tidak dibandingkan mentah ke base karena channel scaling-nya hidup di
jalur gate/up, bukan di satu norm; ia tetap terdekode penuh. Koreksi
penting untuk T41.4: bobot AWQ mentah **tidak boleh** dipakai dengan norm
base — assembly memakai seluruh tensor checkpoint AWQ apa adanya
(norm pendahulu checkpoint sudah ter-fold), sehingga forward benar.

## 4. Sensus EXL2 dan penurunan GroupSizes (T41.3)

Sensus 967 tensor: 169 Linear (168 + `lm_head`), masing-masing
`q_weight/q_scale/q_scale_max/q_groups/q_invperm`, tanpa `__metadata__`
safetensors. Bit per grup teramati 4/5/6/8 (semua dalam subset). Tidak ada
field group-size di config maupun metadata file; penurunan deterministik
dari checkpoint itu sendiri terbukti eksak pada fixture: untuk setiap grup,
`packedRows×32` habis dibagi bits grup tanpa sisa (128 baris/grup atensi
layer awal, 64 layer akhir, 32 MLP, 128 lm_head pada bits 8/6), dan jumlah
baris sama dengan panjang `q_invperm`. Helper
`DeriveEXL2LinearMetadata` mengimplementasikan penurunan ini dan menolak
bentuk yang tidak habis dibagi, startRow tak berurutan, bits tak
didukung, atau total yang tidak sama dengan `q_invperm`. Batas jujur:
derivasi mensyaratkan pembagian eksak; grup parsial terakhir (padding bit)
didukung decoder ketika `GroupSizes` disuplai pemanggil (test golden
20 baris @5bit), tetapi tidak terderivasi dari `q_groups` saja.

Paritas: corr 0.999 (q_proj/down layer0, relL2 ≈0.05), 0.995 (gate layer23),
0.9996 (lm_head vs embed base, relL2 0.027 — base tied tidak menyimpan
`lm_head.weight` terpisah). EXL2 adalah format dengan paritas terbaik dari
ketiganya, konsisten dengan alokasi bit per grup yang lebih tinggi
(rerata ~5–6 bit efektif pada sampel).

## 5. Integrasi registry (T41.2 butir terakhir)

Adapter SafeTensors (storage, TASK_38/39) kini menempelkan ringkasan
kuantisasi dari `config.json` pendamping ke tensor Linear terkuantisasi
pada manifest kanonik saat Inspect/Open locator berkas tunggal
(`artifact_safetensors_quantization.go`); tensor dense tidak diberi
kuantisasi, capabilities tidak berubah (artifact/tensor-readable;
assemblable/executable tetap false di level adapter), dan deklarasi
kuantisasi yang tidak dikenal atau rusak menggagalkan inspeksi daripada
diperlakukan sebagai dense. Attachment saat ini hanya untuk locator
berkas tunggal (jalur sharded internal tidak memuat direktori pada
inspection-nya) — batasan yang dicatat, bukan disembunyikan.
Level status per format hari ini: artifact-readable ✓ (registry),
packed-weight-loaded ✓ (decode penuh 168/169 Linear), model-assembled ✓
(T41.4 di bawah), forward-executable ✓ (forward parity), trainable ✗.

## 6. Assembly dan forward (T41.4)

Entry baru `BuildAndLoadQuantizedDecoderOnlyModel` (direktori config +
satu berkas `model.safetensors`/`output.safetensors`): dekuantisasi
eksplisit seluruh Linear dengan metadata T41.1, cek context antar-Linear,
budget materialisasi inkremental, lalu pengikatan lewat helper binding
yang sama dengan builder dense (`bindLoadedStateToDecoderModel`,
ekstraksi mekanis dari `BuildAndLoadDecoderOnlyModel` — jalur TASK_32
tidak berubah perilakunya, seluruh suite interop tetap hijau).
Ownership: fungsi memiliki tensor sumber dan hasil dekuantisasi, menutup
keduanya sebelum kembali; `Put`/`LoadStateDict` menyalin ke parameter.

Wiring pendukung yang memang belum ada untuk qwen2 (di luar kuantisasi,
dicatat sebagai bagian T41.4):
- Mapping bias `q/k/v_proj.bias` ↔ `attention.query/key/value.bias`.
- Bias atensi efektif builder ditentukan dari plan **atau** tensor bias
  di checkpoint (config terpin tidak menyatakan `attention_bias`, tetapi
  bobotnya berbias); `ModelConfig.AttentionBias` kini diteruskan.
  Penolakan lama `attention_bias=true` di plan/builder dicabut karena
  transformer memang mendukungnya; dua test lama diperbarui ke perilaku
  baru (plan diterima; load ketat gagal pada kunci bias yang hilang).
- Field config qwen2 terkuantisasi diterima parser utama secara ketat:
  `quantization_config` (divalidasi bentuk, ditafsirkan jalur ini),
  `sliding_window`/`max_window_layers` (positif),
  `use_sliding_window=true` ditolak (semantik window belum
  diimplementasikan).
- `lm_head` pada checkpoint tied: bila config secara eksplisit
  menyatakan tie, tensor lm_head terpisah diperlakukan sebagai salinan
  tied redundan dan diabaikan (semantik transformers); konflik resolver
  TASK_32 untuk override pemanggil tetap error.

Hasil kualifikasi nyata (env-gated, prompt bermakna dari tokenizer.json
terpin via implementasi BPE Python independen — parser GoTorch saat ini
hanya mendukung subset normalizer-null milik SmolLM2): ketiga format
terakit (LoadedKeys=290, tied) dan forward cocok dengan model base BF16
terakit lewat jalur dense pada argmax token terakhir
(12095 untuk prompt "The capital of France is", topLogit base 17.20 vs
GPTQ 17.94 / AWQ 17.61 / EXL2 16.41) dengan korelasi logit posisi terakhir
0.971 (GPTQ), 0.974 (AWQ), 0.976 (EXL2). Test sintetik selalu-jalan
memverifikasi nilai parameter hasil dekuantisasi GPTQ dan keberadaan
parameter bias pada model kecil. Durasi test env-gated ±11 menit pada host
Windows AMD64 sesi ini (forward CPU reference untuk model 0.5B lambat;
assembly sendiri didominasi salinan F32) — pengukuran kinerja adalah
pekerjaan T41.5, bukan klaim di sini.

## 7. Batasan yang tersisa (bukan pekerjaan T41.2–T41.4)

- Checkpoint sharded terkuantisasi: ditolak eksplisit oleh entry assembly.
- Kernel packed GPTQ/AWQ/EXL2: tidak ada; jalur satu-satunya adalah
  dekuantisasi penuh ke F32 (fallback eksplisit pada doc entry point).
  Puncak memori assembly adalah kelipatan salinan F32 model (sumber
  terpaket + peta dense + state + parameter) — trade-off tertulis untuk
  T41.5.
- Varian producer di luar fixture terpin per format tetap ditolak
  (AWQ non-GEMM, sparse, bits di luar subset, EXL2 derivasi tak eksak).
- Arsitektur di luar qwen2 untuk assembly terkuantisasi belum teruji;
  entry memakai builder generik, tetapi bukti T41.4 hanya untuk qwen2
  terpin di atas.

## 8. Bukti verifikasi T41.2–T41.4

Host: Windows AMD64, Go `go1.27.4`.
- Env-gated (`GOTORCH_T41_FIXTURE_DIR` menunjuk direktori fixture terpin):
  `TestPinnedGPTQFixtureQualification` PASS 11,9 dtk (SHA + sensus +
  decode 168 + paritas §2); `TestPinnedAWQFixtureQualification` PASS
  11,3 dtk (paritas folded §3); `TestPinnedEXL2FixtureQualification`
  PASS 16,8 dtk (derivasi + decode 169 + paritas §4);
  `TestPinnedQuantizedAssemblyForwardParity` PASS 648,7 dtk dengan
  `-timeout 30m` (GPTQ 170,3 dtk, AWQ 168,9 dtk, EXL2 180,2 dtk; metrik §6).
- Selalu-jalan: `TestSafetensorsAdapterAttachesQuantizationFromSiblingConfig`,
  `TestBuildQuantizedDecoderOnlyModelSyntheticGPTQ`,
  `TestDeriveEXL2LinearMetadata`, test tepi baru (non-contiguous,
  invperm duplikat, zero scales, blok parsial EXL2) — PASS.
- `go test ./src/interop/ ./src/quantization/ -count=1` PASS (tanpa env:
  test terpin ter-skip bersih); `go vet` bersih; `gofmt -l` bersih;
  `go test -race` subset T41 PASS; `go build ./...` PASS; cross-build
  `CGO_ENABLED=0` linux/amd64+arm64 untuk paket terkait PASS.
- `validate-docs.ps1`: tidak ada error terkait TASK_41 (kegagalan global
  yang ada adalah trailing whitespace pada `.venv` tools/* di working
  tree kotor, di luar scope sesi ini).

## 9. Addendum review pasca-T41.6 (2026-12-12)

Review adversarial atas seluruh perubahan T41 menemukan dan memperbaiki:

1. **Kebocoran tensor owned di assembly**: tensor hasil dekuantisasi yang
   dilewati (lm_head tied yang di-skip pada mapping) atau tersisa saat
   mapping gagal tidak pernah ditutup. Kini seluruh tensor owned ditutup
   lewat satu defer di entry assembly. Defer penutupan tensor sumber juga
   dipindah sebelum loop loading (kegagalan di tengah loop sebelumnya
   membocorkan tensor yang sudah dimuat).
2. **Prefix tak dinormalisasi** di `DecodeGPTQLinearWeightWithMetadata`:
   pencarian `g_idx` memakai prefix mentah sehingga prefix berspasi
   lolos validasi tetapi gagal di decoder. Kini dinormalisasi lebih dulu
   (test regresi `TestDecodeGPTQWithMetadataSpacedPrefix`).
3. **`tiedHint` EXL2 mengabaikan override** `opts.TieWeights`: dengan
   override untied atas deklarasi tied, `lm_head` semula ter-skip dekode
   lalu gagal hilang secara menyesatkan. Hint kini mengikuti resolusi tied.
4. **Konflik bias eksplisit**: `attention_bias=false` yang dinyatakan
   eksplisit kini dibedakan dari absen (`HasAttentionBias` pada plan) dan
   bertentangan dengan tensor bias di checkpoint ditolak di builder
   maupun entry terkuantisasi; kasus absen+qwen2 berbias tetap dimuat.
5. **Penjaga validasi layout GPTQ**: `decodeGPTQPrefix` kini memvalidasi
   metadata sebelum penurunan layout (sebelumnya `Bits=0` pada metadata
   tak tervalidasi akan panic pembagian nol di jalur internal).

Seluruh suite paket terkait, test regresi baru untuk butir 2 dan 4,
race subset, build penuh, dan spot-check env GPTQ terpin lulus sesudah
perbaikan. Tidak ada temuan lain yang terkonfirmasi pada file produksi
TASK_41 dalam review ini.
