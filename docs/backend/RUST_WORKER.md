# Rust Worker: Verifikasi Native, Interoperabilitas Go–Rust, Konformansi f64, dan Benchmark — T25.4.7 → T25.7

> **Status:** Verifikasi per 9 Desember 2026 (T25.7) pada Windows AMD64, Go 1.27.4, rustc/cargo 1.100.1.
> **Checklist kanonis:** [TASK_25.md](../internal/planning/TASK_25.md) bagian T25.7.
> **Terkait:** [BATCHED_MATMUL.md](BATCHED_MATMUL.md), [BACKEND_VALIDATION.md](../release/BACKEND_VALIDATION.md), panduan polyglot di `docs/public/guides/POLYGLOT_INTEROPERABILITY.md`, dan README crate di `tools/rust-adapter-worker/README.md`.

## 1. Arsitektur integrasi

Worker Rust (`tools/rust-adapter-worker`, std-only tanpa dependensi crate, tanpa FFI, tanpa CGo) adalah proses terpisah yang berbicara protokol wire `adapterproto` v1 yang sama dengan worker Go mana pun:

- Startup wajib `--listen <addr>` dan token dari environment `GOTORCH_ADAPTER_TOKEN` (tanpa token worker menolak mulai, exit 2). Setiap koneksi berjalan pada threadnya sendiri secara sekuensial per koneksi; maksimum 64 koneksi konkuren, selebihnya ditutup tanpa handshake. Frame `cancel` di tengah komputasi tidak dapat menyela panggilan yang sedang berjalan (hasilnya dibuang client yang sudah berhenti menunggu); pembatalan berlaku antar-panggilan.
- Kontrak wire: handshake terautentikasi (`hello`/`hello_ack` dengan advertisement operasi), panggilan berbingkai dengan payload tensor contiguous row-major little-endian, chunking (≤1 MiB per chunk, payload terakit ≤64 MiB, header ≤64 KiB) dengan verifikasi SHA-256 atas payload terakit, dan frame error terstruktur (`unauthorized`, `invalid-request`, `unsupported-operation`, `protocol-version-mismatch`). Shutdown adalah pertukaran protocol-level (`shutdown` dijawab `bye` lalu koneksi ditutup); terminasi proses adalah milik operator/supervisor karena host Go memperlakukan kehilangan transport sebagai kegagalan yang dapat di-fallback.
- Subset operasi v1 hanya `tensor.matmul.f32` dan `tensor.matmul.f64` rank-2 contiguous. Di sisi Go, `compute.RemoteBackend` hanya menyatakan dukungan untuk subset itu (`Supports` menolak rank lain, dtype lain, layout strided, dimensi nol, dan host big-endian), tidak pernah dipilih registry bawaan secara diam-diam, dan menjalankan fallback yang dikonfigurasi (biasanya referensi Pure Go) bila panggilan remote gagal — output hanya ditulis setelah payload hasil diterima utuh dan divalidasi metadata/digest-nya, sehingga fallback menimpa buffer output secara lengkap.
- Kepemilikan data antar-runtime adalah kepemilikan berbasis salinan: tidak ada pointer yang melintasi batas proses. Client Go menyalin byte input ke payload berbingkai; worker menyalin payload menjadi `Vec<f32/f64>` miliknya sendiri, menghitung, dan mengirim blob hasil baru. Alignment dan representasi adalah little-endian row-major sesuai dtype (`f32`/`f64` IEEE binary32/64), yang diverifikasi oleh test dekode/encode crate dan differential Go.
- Transport adalah TCP polos: token adalah kredensial aplikasi, bukan enkripsi. Dokumentasi crate mewajibkan token berasal dari manajemen secret operator dan leg TCP polos hanya pada host/jaringan lokal tepercaya di belakang proxy penghenti TLS atau tunnel. Worker tidak mengklaim keamanan transport apa pun di luar itu.

## 2. Laporan verifikasi build native

| Pemeriksaan | Perintah | Hasil (9 Des 2026, Windows AMD64) |
|---|---|---|
| Build inkremental | `cargo build --release` | Sukses |
| Build bersih dari direktori target kosong | `CARGO_TARGET_DIR=<tmp> cargo build --release` | Sukses offline (std-only, tanpa unduhan crate); binary 215040 byte |
| Unit test crate | `cargo test --release` | 4/4 lulus: vektor dikenal SHA-256, nilai dikenal matmul f32, matmul f64 + dekode LE, ekstraksi field JSON |
| Toolchain | `rustc --version`, `cargo --version` | 1.100.1 (20ddd0171 2026-11-25) |
| Target terinstal | `rustup target list --installed` | Hanya host `x86_64-pc-windows-msvc` pada mesin ini |

Profil rilis crate adalah `opt-level=3`, `lto=true`, `codegen-units=1` (Cargo.toml), tanpa dependensi sama sekali sehingga permukaan supply-chain-nya adalah toolchain itu sendiri. Verifikasi dari-scratch pada Linux/ARM64 tidak dijalankan di mesin ini; job CI `rust-worker` pada Ubuntu menjalankan build yang sama dari nol bersama test crate dan test Go-nya, yang menjadi bukti lintas platform untuk build tersebut. Hash binary tidak diklaim dapat direproduksi antar direktori build (path build tertanam), jadi integritas artefak apa pun harus melalui checksum/attestation jalur rilis biasa, bukan perbandingan hash biner mentah.

Kebutuhan runtime: binary mandiri tanpa dependensi runtime di luar sistem operasi (tidak ada DLL Rust yang perlu dipasang terpisah untuk target msvc yang umum). Menjalankan di luar loopback/trusted network tanpa perlindungan transport di depan worker adalah di luar kontrak (§1).

## 3. Test interoperabilitas Go–Rust dan stabilitas runtime

Seluruh test berikut opt-in lewat `GOTORCH_RUST_ADAPTER_BIN` (skip bersih tanpanya) dan kini juga dijalankan oleh job CI `rust-worker`:

| Test | Membuktikan |
|---|---|
| `TestRemoteBackendRustWorkerDifferential` (sudah ada) | Hasil Rust vs referensi untuk matmul F32 kecil dan acak n=96, kasus F64 kecil, identitas worker `rust-matmul-worker-1` |
| `TestRustWorkerF64ExtremesConformance` (baru) | Konformansi f64 untuk negatif/nol-mendekati, subnormal minimum (5e-324), magnitudo besar (1e150/1e200), overflow ke Inf, propagasi NaN, dan `Inf×0=NaN`; acak F64 n=128 dalam toleransi |
| `TestRustWorkerRepeatedExecutionAndRecovery` (baru) | 50 panggilan berulang pada satu worker; worker dibunuh di tengah jalan → panggilan berikutnya benar via fallback dan host tidak crash; tanpa fallback kegagalan dilaporkan dan buffer output tidak disentuh (sentinel tetap); worker direstart dan jalur remote berfungsi lagi (dibuktikan dengan backend tanpa fallback) |
| `TestRustWorkerWrongTokenFallsBack` (baru) | Handshake ditolak (`unauthorized`) → fallback benar; tanpa fallback kegagalan dilaporkan |
| `TestRustWorkerConcurrentClients` (baru) | 4 client konkuren × 20 panggilan ke satu worker, seluruh hasil benar |
| `TestRustWorkerBatchedRejectedControlled` (baru) | MatMul rank-3 ditolak `Supports=false` / `ErrUnsupportedBackend` secara terkontrol (batas subset §1) |
| `TestRustWorkerRepeatedStartupShutdown` (baru) | 5 siklus start → panggilan → client close → proses berakhir bersih |

Semantik kegagalan yang terverifikasi: kegagalan worker selalu berakhir sebagai error Go yang dapat diuji (`ErrUnsupportedBackend` untuk di luar subset; error transport/protocol untuk kegagalan panggilan) atau hasil fallback yang benar — tidak pernah crash host, tidak pernah output parsial, tidak pernah deadlock pada jalur yang diuji (test konkurensi dan close memiliki penjaga timeout).

Memori proses worker selama beban berulang (sampling `WorkingSet64` pada proses worker nyata di mesin ini selama benchmark 500 iterasi per ukuran): nilai teramati berfluktuasi pada kisaran 4,7–9,7 MB tanpa pertumbuhan monoton, sejalan dengan alokasi per-panggilan (matriks n=512 adalah ~2 MiB per tensor) yang dibebaskan antar-panggilan. Worker tidak menyimpan state antar-panggilan selain tabel koneksi aktif yang dibatasi 64.

## 4. Konformansi numerik f64

Go `float64` dan Rust `f64` sama-sama binary64 IEEE 754, tetapi kesetaraan bit-per-bit tidak dituntut dan tidak terjadi secara umum: kernel Rust menjumlahkan dalam urutan i-k-j (baris luar, K tengah) dengan akumulasi `+=` per elemen, sedangkan referensi Go menjumlahkan per elemen output secara serial atas K (jalur contiguous memakai blocking baris). Compiler Rust pada profil rilis dapat membentuk FMA; compiler Go pada jalur referensi kontigu juga dapat. Urutan yang berbeda ini menghasilkan perbedaan pembulatan pada orde epsilon mesin dikalikan jumlah suku — persis alasan toleransi dipakai.

Toleransi yang dipakai adalah `compute.DefaultTolerance(OpMatMul, Float64)` = Abs 1e-10, Rel 1e-9 dengan kriteria `|got−want| ≤ Abs + Rel×max(|got|,|want|)` dan semantik khusus NaN (sama hanya dengan NaN) dan infinity (sama hanya bila tanda sama). Konformansi diuji untuk:

- aritmetika dasar dan matmul kecil dengan nilai eksak (21.5, 25, 43, 50);
- nilai negatif dan mendekati nol (termasuk 1e-300 dan subnormal minimum 5e-324, yang produknya underflow ke nol pada kedua sisi);
- magnitudo besar (1e150) dan overflow hasil ke `+Inf` (1e200 × 1e200);
- propagasi NaN dari input dan `Inf×0=NaN` di dalam akumulasi — keduanya identik antara Rust dan referensi;
- matmul acak F64 n=128 dalam toleransi di atas.

Reduksi tensor di luar matmul (mis. sum) bukan bagian subset worker v1 dan tidak diklaim: worker hanya mengeksekusi matmul rank-2, dan segala sesuatu di luar itu ditolak/`Supports=false` untuk ditangani backend lain.

## 5. Benchmark dan evaluasi overhead

Benchmark end-to-end yang sudah ada (`BenchmarkMatMulDirectReference`, `BenchmarkMatMulRemoteGoWorker`, `BenchmarkMatMulRemoteRustWorker` — semuanya melalui loopback TCP termasuk framing, transfer chunked, verifikasi digest, dan kedua kernel), dijalankan ulang 9 Desember 2026 (Windows AMD64, Ryzen 5 5600G, Go 1.27.4, rustc 1.100.1 release, `-benchtime=20x`):

| Backend | n=128 | n=256 | n=512 |
|---|---|---|---|
| Direct Pure Go reference | 1.34 ms/op | 9.69 ms/op | 71.1 ms/op |
| Remote Go test worker | 2.24 ms/op | 14.1 ms/op | 96.6 ms/op |
| Remote Rust worker | 1.41 ms/op | 6.74 ms/op | 32.9 ms/op |

Angka ini konsisten dengan pengukuran tercatat sebelumnya di README crate (termasuk catatan bahwa sampel tunggal n=256 sebelumnya adalah outlier yang menguntungkan). Overhead integrasi terlihat langsung dari selisih terhadap direct pada ukuran kecil: pada n=128 jalur remote kalah oleh framing/transfer; pada n=256 Rust hanya marginal; pada n=512 Rust konsisten sekitar 2× lebih cepat dari referensi pada host ini. Overhead startup proses + handshake adalah biaya satu kali urutan puluhan milidetik yang teramortisasi pada koneksi panjang.

Rekomendasi workload yang didokumentasikan: delegasikan ke Rust worker hanya ukuran di mana pengukuran pada host deployment benar-benar menunjukkan keuntungan (kaidah praktis dari data di atas: mulai dari n≥256, keuntungan konsisten pada n≥512); untuk ukuran kecil jalur Pure Go lokal lebih murah dan selalu benar. Tidak ada klaim performa lintas platform: angka di atas adalah pengukuran satu host, dan pemilihan backend tetap eksplisit oleh aplikasi (tidak pernah dipilih registry bawaan secara diam-diam).

## 6. Pemetaan terhadap acceptance criteria T25.7

- [x] Rust Worker dapat dikompilasi pada target yang didukung — build bersih dari target kosong dan test crate pada Windows AMD64 lokal (§2); job CI `rust-worker` menambahkan bukti build Linux dari nol.
- [x] Proses startup dan shutdown berjalan normal — siklus startup/shutdown berulang teruji (§3), termasuk penolakan mulai tanpa token dan bind error non-nol.
- [x] Komunikasi Go–Rust memenuhi kontrak — handshake/token, framing+chunking+digest, error terstruktur, dan `bye` shutdown (§1, §3).
- [x] Tidak ada memory corruption — tidak ada FFI; semua data melintasi batas sebagai byte berversi protokol dengan validasi panjang/digest di kedua sisi (§1), dan digest payload diverifikasi ulang oleh worker pada setiap panggilan yang berhasil.
- [x] Tidak ada resource leak yang tidak dapat dijelaskan — worker stateless per panggilan; sampling memori proses selama 1500 panggilan benchmark tetap pada kisaran 4,7–9,7 MB tanpa pertumbuhan (§3).
- [x] Operasi f64 memenuhi numerical tolerance — §4 dengan toleransi terdokumentasi, termasuk ekstrem/NaN/Inf.
- [x] Error Rust Worker dapat ditangani oleh host Go — kill worker, token salah, dan panggilan tanpa fallback semuanya berakhir sebagai error Go terkontrol atau hasil fallback yang benar (§3).
- [x] Repeated execution berhasil — 50 panggilan berurutan, 5 siklus proses, dan benchmark ratusan iterasi (§3, §5).
- [x] Concurrency bekerja sesuai kontrak — banyak client konkuren ke satu worker benar; kontrak per-koneksi sekuensial dinyatakan (§1, §3).
- [x] Benchmark tersedia untuk mengevaluasi overhead integrasi — §5 dengan angka terukur dan kaidah pemilihan ukuran.
