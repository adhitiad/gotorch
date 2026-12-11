# Qualification TASK_37 T37.1 — End-to-End Workflow Qualification

> **Status:** T37.1 selesai dieksekusi 2026-12-11 pada host lokal:
> seluruh butir checklist T37.1 dijalankan dan lulus pada cakupan yang
> dinyatakan per butir di §3. Ini kualifikasi workflow, bukan benchmark
> kompetitif; klaim platform tetap satu host (T37.3 terpisah).
> **Kanonik:** TASK.md §3.2 baris TASK_37 / TASK_37.md: T37.1 /
> Off-task: tidak ada.
> **Baseline kode:** `main` @ `c58eaf0`, working tree **kotor** (115 entri
> `git status --porcelain`, termasuk 3 file T37.0 dan perubahan TASK_35/36
> yang belum ter-commit). Semua hasil di dokumen ini berlabel
> pengukuran lokal dirty-tree: bukti workflow berjalan, **bukan** baseline
> publishable. Native CI atas tree bersih tetap prasyarat T37.2/T37.4.
> **Host:** Windows AMD64, Ryzen 5 5600G (12 logical), Go 1.27.4.
> **Fixture terverifikasi hash sebelum run:** `model.safetensors` SmolLM2
> SHA-256 `5af571cb…8ab8c` dan `qwen2.5-0.5b-instruct-q6_k.gguf`
> `2f822336…c7f5` — keduanya cocok persis dengan pin T32.0/T36.0.
> Fixture berada di luar repo (`%TEMP%\opencode\smollm2-83212e1e\`,
> `%TEMP%\opencode\t36\`) sesuai pola env-gated yang sudah ada; tidak
> di-vendor.

## 1. Metode

Setiap butir dijawab dengan menjalankan test kualifikasi yang sudah ada di
repo (tier CI selalu-jalan dan tier env-gated checkpoint terpin), bukan test
baru. Seluruh run kecuali dinyatakan lain memakai baseline Pure Go wajib:
`CGO_ENABLED=0`, `GOAMD64=v1`, tanpa build tag
(`gotorch_blas`/simd/akselerator tidak aktif,
`GOTORCH_OPENBLAS_LIBRARY` tidak disetel) — adapter opsional terisolasi
dengan demikian tidak aktif dan tidak dihitung sebagai baseline Pure Go.
Pengecualian tunggal: dua test konkuren diulang di bawah `-race` dengan
`CC=gcc` (konfigurasi default lingkungan `CC=zig cc` gagal di tahap link
biner race Windows — kegagalan lingkungan, bukan kegagalan test; tercatat di
§4).

## 2. Perintah dan hasil persis

| # | Perintah (env relevan) | Hasil |
|---|---|---|
| 1 | `GOTORCH_SMOLLM2_CHECKPOINT_DIR=<snapshot terpin> go test ./src/interop -run TestSmolLM2PinnedCheckpointQualification -v -count=1 -timeout 30m` (CGO=0) | **PASS 20.36s.** Digest semua file terverifikasi sebelum load; budget admission pada estimasi heap eksak terverifikasi (assert internal test: usage budget kembali 0 sesudah load); fase index_parse/tensor_mapping/shard_reads/conversion/binding tercatat; top token `7042` logit `15.965481` — cocok dengan referensi PyTorch/transformers pada kualifikasi T32.5. |
| 2 | `GOTORCH_SMOLLM2_TOKENIZER_JSON=<tokenizer.json terpin> go test ./src/data -run TestHuggingFaceByteLevelTokenizerPinnedParity -v` | **PASS 0.09s.** Token-ID dan decode cocok ID-per-ID dengan golden turunan library `tokenizers` referensi pada tokenizer terpin yang sama. |
| 3 | `go test ./src/nncompile -run 'TestCompiledDecoder|TestDecoder'` | **PASS 7.4s.** Lowering, KV parity, session, bucketed static-shape, optimasi, deterministik, cleanup langkah gagal, dan batas — seluruh suite decoder TASK_33 pada subset sintetis yang dideklarasikan. |
| 4 | `go test ./src/transformer -run KV` | **PASS.** Suite KV eager (state inkremental, chunking, batas). |
| 5 | `go test ./src/training -run 'TestT34\|TestT35'` (tier CI tiny) | **PASS 2.3s.** SFT loaded-checkpoint E2E, resume equivalens, corrupt/missing/identity-mismatch leaves state, failed save tanpa file parsial, cancellation membuang grup parsial; LoRA recipe validasi dan update-hanya-adapter. |
| 6 | `go test ./src/peft` (paket penuh) | **PASS 1.0s.** Injeksi, frozen base, adapter file round-trip, merge/unmerge, targeting. |
| 7 | `go test ./src/inference -run 'TestGGUFQ6KPackedRowFallbackDense\|TestGGUFQ6KPackedConcurrentCancelReuse\|TestGGUFQ6KMalformedMetadataRejected\|TestGGUFLoadQ6KBudgetPacked\|TestGGUFLoadQ6KReferenceForward\|TestGGUFLoadQ6KPackedWeightsMatchesDense\|TestGGUFIncrementalEOSStopAndCancellation\|TestGGUFLoadCancelledContextNoLeak\|TestGGUFGenerateCancelledContextLeavesNoBudgetResidue\|TestT30RepeatedLifecycle\|TestModelSessionInferFailureAndCancelReleaseBudget' -v` | **PASS 11/11 (1.1s).** Fallback baris non-kelipatan-blok ke dense eksplisit; konkuren+cancel+reuse packed; metadata tak dikenal dan range terpotong ditolak; budget packed; forward referensi vs packed cocok; EOS/cancel inkremental; load/generate cancelled tanpa kebocoran budget; lifecycle berulang. |
| 8 | `go test ./src/interop -run 'TestBuildAndLoadFromDirectoryBounds\|TestCheckpointResolutionErrorSanitizationAndTraversal\|TestCheckpointCancellationDuringConversion\|TestBuildAndLoadFromDirectoryLayoutAndFormatRejections\|TestCheckpointResolution'` dan `go test ./src/generation -run 'TestGeneratorContextCancellation\|TestBlockKVCacheCloseAndCancelReleaseLeases'` | **PASS.** Batas ukuran/tensor/shard/materialisasi, traversal dan sanitasi error, cancellation selama konversi (tidak ada model terbit), penolakan format di luar SafeTensors. |
| 9 | `GOTORCH_T36_Q6K_PATH=<q6_k terpin> go test ./src/inference -run TestGGUFRealQ6KPackedBindSmoke -v` | **PASS 5.45s.** `packedDowns=24` terikat packed; generate pada checkpoint nyata. |
| 10 | `GOTORCH_T36_Q6K_PATH=<q6_k terpin> GOTORCH_T36_Q6K_MODE=packed go test ./src/inference -run TestGGUFRealQ6KPerfEvidence -v` | **PASS 28.67s.** Parse 291 tensor; load/bind packed 1,640 ms; prompt_ids `[785 6722 315 9625 374]`; **3 measured run menghasilkan token identik** `[12095 13 1084 374 279 7772 3283 304]` (" Paris. It is the largest city in"); TTFT median 1,081 ms; decode mean 264.6 ms/token dalam tracer (3.78 tok/s); kualitas 4/4 prompt terpin masuk akal; close tercatat 7 ms. Token identik dengan rekor T36.4 pada checkpoint dan metode yang sama. |
| 11 | `GOTORCH_SMOLLM2_CHECKPOINT_DIR=<snapshot terpin> go test ./src/training -run TestT34SmolLM2PinnedTrainingQualification -v` | **PASS 140.41s.** Epoch loss 1.8832622439912694 → 1.4417629519896498 (2 step SGD); eval before 1.8832622439912694 → after 1.1671070764949114; checkpoint/restore eval identik (assert internal test). Angka cocok dengan qualification record T34.5. |
| 12 | `GOTORCH_SMOLLM2_CHECKPOINT_DIR=<snapshot terpin> go test ./src/training -run TestT35SmolLM2PinnedLoRAQualification -v` | **PASS 66.03s.** Loss 1.8832622439912694 → 1.833967603036033; eval 1.8832622439912694 → 1.7859634966201152; adapter file 954686 byte (identik dengan rekor T35.5); `evalLoaded == evalRestored == 1.7859634966201152` persis. |
| 13 | `CC=gcc go test -race ./src/inference -run TestGGUFQ6KPackedConcurrentCancelReuse` dan `go test -race ./src/nncompile -run TestCompiledDecoderSessionConcurrentCalls` | **PASS keduanya** (2.0s / 1.9s) di bawah race detector. |
| 14 | `CGO_ENABLED=0 GOAMD64=v1 go build ./...` dan `go vet` pada paket interop/data/nncompile/training/peft/inference/generation/transformer | **exit 0 keduanya.** Build repo penuh tanpa cgo dan tanpa toolchain C; tidak ada tag opsional yang aktif pada run baseline mana pun di dokumen ini. |

## 3. Pemetaan butir T37.1 ke bukti

| Butir T37.1 | Bukti (baris §2) | Batas yang dinyatakan |
|---|---|---|
| Load checkpoint terpin via TASK_32; validasi identitas model/tokenizer | #1, #2 | Checkpoint tunggal terpin Jalur A (audit T37.0 §4.1); digest diverifikasi test sebelum load; forward cocok referensi PyTorch pada checkpoint yang sama. |
| Tokenisasi deterministik, prefill, generate inkremental, cancellation, lifecycle request berulang | #1, #2 (tokenisasi+forward deterministik Jalur A), #3, #4 (KV inkremental), #7, #8 (cancel), #10 (prefill + decode 3 run identik, close) Jalur B | Prefill/decode inkremental pada checkpoint nyata dibuktikan di jalur GGUF (Jalur B, §10); pada Jalur A buktinya forward+greedy deterministik dan suite KV eager/compiled sintetis. Tidak ada klaim KV-inkremental pada model HF terpin secara khusus. |
| Inferensi decoder eager dan compiled sesuai deklarasi TASK_33 | #3 | Subset terdeklarasi TASK_33 adalah fixture sintetis llama-family (float32/float64, static-shape); compiled pada checkpoint nyata SmolLM2 **belum** dikualifikasi oleh pekerjaan mana pun dan dokumen ini tidak mengklaimnya. Klasifikasi TASK_33 functional-not-faster tetap berlaku. |
| SFT terbatas via TASK_34 + verifikasi resume | #5 (tier CI resume), #11 (tier terpin: loss turun, restore eval identik) | Tier terpin adalah 2 step SGD pada fixture instruksi T34; bukti wiring dan resume, bukan kualitas model. |
| LoRA training, adapter save/load, inferensi via TASK_35 | #5, #6, #12 | Cakupan TASK_35: dense Linear float32 eager, target q/v; tier terpin membuktikan base beku, adapter persisten 954686 byte, dan eval identik sesudah load file mandiri maupun restore checkpoint v4. QLoRA/DoRA/dll. di luar klaim. |
| Eksekusi terkuantisasi + perilaku fallback eksplisit via TASK_36 | #7 (fallback baris ke dense, packed==dense), #9, #10 (packed nyata Q6_K, 24 proyeksi `ffn_down` packed) | Satu tipe K terpilih (Q6_K) pada satu file terpin. File kualifikasi Q4_0 TASK_30 tidak tersedia di direktori fixture sesi ini; jalur packed Q4_0 dibuktikan oleh suite sintetis #7 dan rekor TASK_30, bukan run env-gated sesi ini. |
| Input malformed, batas memori, cancellation, load/close berulang, request konkuren | #7, #8, #13 (race), #10 (3 request berurutan + close) | Batas yang dibuktikan adalah batas yang dipakai test yang ada (IndexLimits/FileLimits/LoadLimits, budget packed, lease KV). Tekanan memori pada fit model besar tidak diuji; RSS hanya tercatat (#1, #10). |
| Baseline CPU Pure Go wajib jalan tanpa toolchain/runtime Python/Rust/C/C++; adapter opsional terpisah dan tidak dihitung | #1–#14 dengan `CGO_ENABLED=0 GOAMD64=v1` tanpa tag; #14 build repo penuh exit 0 | “Tanpa toolchain” dibuktikan dalam arti build dan test tidak *memerlukannya* (cgo mati, tidak ada tag). Host sesi ini memang memiliki gcc/Python/Rust terpasang untuk alat lain, tetapi tidak ada yang dipanggil oleh jalur yang diukur; bukti negatif yang lebih kuat (host tanpa toolchain sama sekali) adalah urusan CI `CGO_ENABLED=0` di runner bersih pada T37.3. |

## 4. Kegagalan lingkungan yang ditemui dan disposisinya

- Run `-race` pertama gagal pada tahap **link** dengan konfigurasi bawaan
  lingkungan `CC=zig cc -target x86_64-windows-gnu` (“unable to find dynamic
  system library synchronization”). Dengan `CC=gcc` eksplisit kedua test
  konkuren lulus di bawah race detector (#13). Ini batasan toolchain lokal,
  dicatat agar tidak ada yang membaca kegagalan pertama sebagai kegagalan
  kode — dan agar T37.3 memakai CI Linux race yang otoritatif.

## 5. Yang sengaja tidak diklaim dokumen ini

- Tidak ada angka kompetitif terhadap PyTorch/Candle/Burn/TensorFlow
  (itu T37.2), tidak ada angka multi-platform (itu T37.3), dan tidak ada
  pernyataan kesiapan rilis (itu T37.4).
- Kualifikasi adalah **dirty-tree satu host**: membuktikan workflow terpadu
  berjalan dan deterministik, bukan menetapkan baseline yang dapat
  dibandingkan lintas sesi. Sebelum T37.2 mengutip angka apa pun, TASK_35/
  TASK_36 harus terkunci pada commit bersih dengan native CI hijau.
- SFT/LoRA tier terpin adalah bukti lifecycle 2-step pada fixture kecil;
  bukan bukti kualitas fine-tuning.

## 6. Verifikasi dokumen ini

- Setiap perintah pada §2 dijalankan sesi ini dengan output PASS/exit 0 yang
  dikutip; tidak ada test yang di-skip diam-diam pada tier yang diklaim
  (env fixture disetel eksplisit dan hash diverifikasi di header).
- `git status --porcelain` = 115 entri sesudah run (112 lama + 3 file T37.0):
  tidak ada artefak test yang tertinggal di repo.
