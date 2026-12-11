# TASK_37 T37.3 — Platform and Compatibility Qualification Record

> **Status:** T37.3 dilaksanakan 2026-12-11/12. Windows AMD64
> terkualifikasi native lokal penuh; Linux AMD64 terkualifikasi
> eksekusi runtime di WSL2 pada host fisik yang sama (dengan tier
> terpin SmolLM2 yang sengaja dilewati); Linux ARM64 **hanya**
> cross-build lokal — runtime native ARM64 hanya melalui job CI
> committed-tree yang dirujuk di §4, bukan klaim dari sesi lokal ini.
> **Kanonik:** TASK.md §3.2 baris TASK_37 / TASK_37.md: T37.3 /
> Off-task: tidak ada.
> **Baseline kode:** `main` @ `c58eaf0`, working tree kotor (perubahan
> TASK_35/36 dan T37 belum ter-commit). Bukti lokal sesi ini karena itu
> berlabel dirty-tree; bukti CI yang dikutip berlaku untuk committed
> HEAD `c58eaf0` dan dinyatakan terpisah di §4.
> **TASK_20/P24-008 tetap TERBUKA** (§7) — dokumen ini tidak menutupnya.

## 1. Matriks platform (ringkasan verdict)

| Platform | Cara bukti sesi ini | Runtime qualification lokal? | Keterangan |
|---|---|---|---|
| Windows AMD64 | `go test ./...` penuh CGO_ENABLED=0; tier terpin T37.1 | **Ya — native lokal penuh** | 69 paket `ok`, 0 FAIL (log tertahan §8). |
| Linux AMD64 | Test binary cross-compile (GOOS=linux) dieksekusi di WSL2 Ubuntu pada host fisik yang sama + 1 tier nyata GGUF terpin | **Ya — eksekusi runtime Linux**, dengan label WSL2/hypervisor (preseden yang sama dengan catatan P24-008/TASK_30 §17) | 356 test lulus pada 8 paket kunci; 5 tier env-gated SmolLM2 sengaja dilewati (§3). |
| Linux ARM64 | `GOOS=linux GOARCH=arm64 go build ./...` + kompilasi test binary | **Tidak** — cross-build saja lokal (tidak ada hardware ARM64/QEMU/Docker di environment ini) | Bukti runtime ARM64 hanya dari CI native pada committed HEAD (§4), dinyatakan sebagai bukti CI, bukan bukti sesi lokal. |
| macOS / Windows ARM64 / lainnya | — | **Tidak diverifikasi, tidak diklaim** | Konsisten dengan catatan TASK_25: platform non-matriks tidak diinferensikan. |

Cross-compilation tidak pernah dilabeli runtime qualification di
dokumen ini: setiap baris di atas menyebut cara buktinya.

## 2. Windows AMD64 (native)

- `CGO_ENABLED=0 GOAMD64=v1 go test ./... -count=1`: **exit 0, 69 paket
  ok, 0 FAIL** (dihitung dari log mentah yang tertahan). Ini melengkapi
  tier terpin yang sudah lulus di T37.1 (SmolLM2 load/tokenizer/SFT/LoRA
  env-gated dan GGUF Q6_K nyata) pada host Windows yang sama.
- Build baseline Pure Go repo penuh juga exit 0 di T37.1 §2#14.
- Artefak: `tools/gotorch-benchmark/inputs/windows-full-test-cgo0.txt`.

## 3. Linux AMD64 via WSL2 (eksekusi runtime, label hypervisor)

Lingkungan: kernel `Linux 6.18.33.1-microsoft-standard-WSL2 x86_64`,
memori WSL total 7,582 MB, distribusi Ubuntu (tanpa toolchain Go di
dalam WSL). Metode (preseden `t36/linux/*.test` TASK_36): test binary
cross-compile `GOOS=linux GOARCH=amd64 CGO_ENABLED=0` dari Windows,
lalu dieksekusi di WSL dari direktori paket asli di `/mnt/e/...`
sehingga fixture `testdata` relatif terbaca. Kompilasi di Windows ≠
bukti; eksekusinya yang di WSL adalah buktinya.

| Paket | Pola run | PASS | FAIL | SKIP |
|---|---|---:|---:|---:|
| interop | `TestBuildAndLoad\|TestCheckpoint\|TestSmolLM2Pinned` | 44 | 0 | 2 |
| nncompile | `TestCompiledDecoder\|TestDecoder` | 51 | 0 | 0 |
| inference | `TestGGUFQ6K\|TestGGUFLoadQ6K\|TestT30Repeated\|TestGGUFIncremental` | 15 | 0 | 0 |
| transformer | semua | 73 | 0 | 0 |
| training | `TestT34\|TestT35` | 34 | 0 | 2 |
| data | `TestHuggingFace` | 12 | 0 | 1 |
| generation | semua | 73 | 0 | 0 |
| peft | semua | 54 | 0 | 0 |

Skip yang disengaja (tier env-gated fixture terpin, env tidak disetel
pada run WSL): `TestSmolLM2PinnedCheckpointQualification`,
`TestSmolLM2PinnedInferenceTimingT37`,
`TestT34SmolLM2PinnedTrainingQualification`,
`TestT35SmolLM2PinnedLoRAQualification`,
`TestHuggingFaceByteLevelTokenizerPinnedParity`. Alasan dicatat
terang: fixture SmolLM2 tidak dikonfigurasi untuk WSL sesi ini dan
batas memori WSL (7.5 GB) membuat load terpin yang di Windows memakai
heap ±3.1 GB berisiko; tier sintetis/CI dari paket yang sama tetap
lulus di Linux. Satu tier nyata tetap dijalankan di Linux:
`TestGGUFRealQ6KPackedBindSmoke` dengan
`GOTORCH_T36_Q6K_PATH` menunjuk file Q6_K terpin yang sama —
**PASS 93.02s** di WSL (`packedDowns=24`, generatedIDs `[4 5 6]`,
identik dengan run Windows). Artefak:
`tools/gotorch-benchmark/inputs/linux-wsl/*.log`.

Kontensi hypervisor WSL2 dinyatakan sebagai limitasi: angka waktu
Linux dari sesi ini tidak dibandingkan dengan Windows sebagai klaim
platform (dan memang tidak ada timing WSL yang dikutip sebagai hasil
kompetitif di dokumen ini).

## 4. Linux ARM64 — cross-build lokal + bukti CI committed-tree (terpisah)

Lokal (cross-build **saja**, bukan runtime):

- `GOOS=linux GOARCH=arm64 CGO_ENABLED=0 go build ./...` — exit 0.
- `go test -c` untuk `src/interop` dan `src/nncompile` — exit 0
  (binary ELF arm64 terkompilasi; tidak dieksekusi di mesin ini karena
  tidak ada hardware ARM64, QEMU, atau Docker).

Bukti CI (committed HEAD `c58eaf0`, **bukan** dirty tree lokal):
`gh run view 48741479604` (Go CI, 2026-12-11) — semua job relevan
**success**, termasuk `test (ubuntu-24.04-arm, linux, arm64)`,
`SIMD experiment (ubuntu-24.04-arm, arm64)`, dan
`Accelerator contract/fallback tests (ubuntu-24.04-arm, arm64)`, di
samping job Windows/Linux AMD64, Rust worker, OpenBLAS bench Linux,
dan version-consistency. Job `API compatibility gate` berstatus
skipped pada push (gate PR-only, konsisten dengan catatan TASK_25).
Dokumentasi untuk run yang sama lulus (48741479750).

Artinya untuk committed HEAD: suite test repo terbukti berjalan
native di runner ARM64. Artinya **tidak** untuk dirty tree lokal
sesi ini dan tidak untuk angka benchmark ARM64: job CI tersebut
menjalankan test, bukan kolektor benchmark untuk HEAD ini sesi ini.

## 5. Backend availability dan jalur fallback per platform

Sumber kontrak: `docs/public/guides/CPU_COMPUTE.md` dan snapshot
`machine.json` kolektor sesi ini (Windows: AVX2+AES terdeteksi,
backend terdaftar pada build normal hanya `purego-reference`).

| Backend | Windows AMD64 | Linux AMD64 | Linux ARM64 | Fallback |
|---|---|---|---|---|
| Pure Go reference | Selalu tersedia (default; wajib) | Selalu tersedia | Selalu tersedia (cross-build lokal + CI native test) | — (ini jalur fallback-nya) |
| SIMD (`archsimd-cpu`, `GOEXPERIMENT=simd`) | Opsional opt-in; host sesi ini AVX2 terdeteksi; CI SIMD job sukses | Opsional opt-in; CI SIMD job sukses | Opsional opt-in (ASIMD); CI SIMD job sukses pada `ubuntu-24.04-arm` | Tanpa eksperimen/fitur CPU: backend tidak terekspos, registry memakai reference; dispatch wajib memeriksa snapshot fitur CPU (`DetectCPUFeatures`), bukan `GOARCH` saja |
| OpenBLAS (`-tags=gotorch_blas` + `GOTORCH_OPENBLAS_LIBRARY`) | Tidak terkonfigurasi pada host sesi ini (`openblas_library` kosong di artefak kolektor) — dinyatakan apa adanya | CI OpenBLAS bench job sukses (library di environment CI) | Tidak diklaim sesi ini | Tanpa tag/env/lib: registry tetap fallback ke reference; salah konfigurasi harus terlihat, bukan diam-diam |
| Accelerator contracts (GPU/TPU/NPU packages) | CI hardware-free contract jobs sukses di ketiga platform | sama | sama | Contract test menuntut deklarasi kemampuan jujur + fallback Pure Go CPU; **bukan** bukti eksekusi perangkat fisik |
| Rust worker (komponen opsional terpisah) | Bukan bagian baseline Pure Go; CI `Rust worker (native verification)` sukses di Linux | — | — | Jalur Go murni tidak bergantung padanya; dilaporkan terpisah sesuai §3 audit T37.0 |

Tidak ada klaim eksekusi fisik GPU/TPU/NPU dan tidak ada klaim
distributed multi-host di dokumen ini; keduanya tetap di luar
kualifikasi T37.3 dan di luar baseline CPU yang dinyatakan.

## 6. API compatibility terhadap baseline terpilih (`v0.2.7`)

Metode: algoritma `.github/scripts/check-api-compat.ps1` persis
(normalisasi deklarasi `go doc -all` per paket, diff himpunan).
Skrip aslinya gagal pada sesi lokal ini sebelum perbandingan karena
PowerShell 5.1 memperlakukan stderr progres `git worktree add`
sebagai error terminasi (di CI pwsh tidak terjadi); algoritma yang
sama dijalankan lewat replika Python agar bukti tetap dapat
direproduksi. Dump permukaan tertahan di
`tools/gotorch-benchmark/inputs/api-dumps/`.

Hasil pada tree sesi ini (dirty): permukaan dasar `v0.2.7`
(`d26dd36`) 10,128 deklarasi; permukaan kini 10,742; **kandidat
breaking 15, tambahan kompatibel 629**.

Atribusi kandidat breaking (semuanya perubahan committed historis
yang mendahului TASK_37; diverifikasi dengan `git log -S`):

| Kandidat | Atribusi | Catatan migrasi |
|---|---|---|
| `gotorch Version = "0.2.7"` | Evolusi metadata versi berikutnya | — (aturan versi di MIGRATION.md) |
| `inference.BatchDecision/BatchGroup` (+field) | `bc1edcd` cleanup dead code, 2026-12-10 | Sudah ada di MIGRATION.md:77 dengan pengganti (`RequestScheduler`, `PrefillChunkSize`) |
| `inference.CollectBatch/GroupCompatible/RunBatchSequential/ChunkPrefill` | `bc1edcd` (pengenalan historis `c665d5b`) | sama, MIGRATION.md:77 |
| `training.SFTConfig.Packing` | `9ea46bf` TASK_34 | **Ditambahkan sesi ini** ke MIGRATION.md (Main branch / unreleased) |
| `transformer.NewLMHead` signature | Evolusi sejak `2d9d15a` (TASK_6) | **Ditambahkan sesi ini** ke MIGRATION.md (parameter `weightStorage` baru) |
| `transformer.NewTokenEmbedding` signature | Evolusi sejak TASK_6 | **Ditambahkan sesi ini** ke MIGRATION.md (parameter `skeleton bool` baru) |

Disposisi butir migration-notes: perubahan API publik yang
disengaja **oleh TASK_37 sendiri tidak ada** — diff yang
diatribusikan ke T37 hanyalah file test baru
(`src/interop/hf_checkpoint_bench_t37_test.go`), harness di `tools/`
(di luar modul), dan dokumentasi. Karena itu tidak ada migration
note baru yang lahir dari perubahan T37; dua catatan di atas
ditambahkan di T37.3 untuk menutup celah dokumentasi perubahan
historis yang terdeteksi oleh re-run ini. Gate CI untuk pengecekan
ini tetap PR-only (`skipped` pada push di run 48741479604), konsisten
dengan catatan TASK_25 — hasil re-run lokal ini bukan pengganti gate
PR tersebut, melainkan bukti sesi ini.

## 7. Disposisi TASK_20 / P24-008: tetap terbuka

Butir yang masih terbuka di TASK_20 T20.7 (satu-satunya butir belum
tercentang di sana) mensyaratkan benchmark yang melaporkan distribusi
latensi, throughput, dan memori pada matriks platform yang
didukung. Bukti T37.3 **tidak** memenuhi kriteria penuh itu:

1. Linux AMD64 lokal adalah eksekusi WSL2 pada host fisik yang sama
   (bukan runner native terpisah), dan hanya subset paket kunci yang
   dijalankan — bukan set benchmark komparatif penuh.
2. Linux ARM64 lokal adalah cross-build; bukti CI native-nya adalah
   keberhasilan job **test** pada committed HEAD, bukan pengukuran
   benchmark set yang sama untuk tree ini.
3. Angka sesi ini berasal dari dirty tree (interim), bukan baseline
   bersih yang dapat dibandingkan lintas platform secara publishable.

Karena itu P24-008 **tidak ditutup** oleh TASK_37, dan file TASK_20 /
TASK_25 tidak diubah oleh T37.3. Penutupan tetap mensyaratkan
kriteria penuh TASK_20 terpenuhi dan rekonsiliasi TASK_20/TASK_25
oleh owner gate tersebut. Klaim platform di dokumen ini dibatasi
persis pada bukti di §1–§4.

## 8. Artefak verifikasi sesi ini

- Windows: `tools/gotorch-benchmark/inputs/windows-full-test-cgo0.txt`
  (69 ok / 0 FAIL), melengkapi tier terpin T37.1.
- Linux WSL2: `tools/gotorch-benchmark/inputs/linux-wsl/*.log`
  (8 paket + Q6_K smoke), binary cross-compile di luar repo.
- ARM64 cross-build: exit code build/test-binary di atas (binary
  tidak dieksekusi; tidak ditahan sebagai bukti runtime).
- CI committed HEAD: `gh run view 48741479604` (Go CI success,
  termasuk job native `ubuntu-24.04-arm`).
- API compat: `tools/gotorch-benchmark/inputs/api-dumps/`
  (base/current/breaking; 15 kandidat teratribusi §6).
- Backend: `tools/gotorch-benchmark/inputs/summary.md` +
  `results.json` (machine snapshot), `CPU_COMPUTE.md`.
