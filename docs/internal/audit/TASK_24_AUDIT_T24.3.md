# Audit T24.3 — Protokol Adapter/Worker Berversi (`src/adapterproto`)

Tanggal: 2026-12-09. Scope: implementasi T24.3 (P28-004) di atas
kebijakan negosiasi T24.1 (`TASK_24_AUDIT_T24.1.md`) dan profil artefak
T24.2 (`TASK_24_AUDIT_T24.2.md`). Status tugas tetap di `TASK.md` dan
`TASK_24.md`.

## 1. Keputusan tempat & bentuk

Protokol ditempatkan pada paket baru **`src/adapterproto`** (versi
protokol wire 1), bukan di dalam `src/gateway` atau `src/compute`:

- `src/gateway` adalah data plane inferensi teks (chat/embeddings);
  protokol operasi tensor bukan jalur inferensi kedua dan tidak boleh
  menyalip direktori/lease gateway.
- `src/compute` adalah paket kernel lapis rendah; mengimpor
  autentikasi serving ke sana membalik arah dependensi yang benar.
  Registrasi worker remote sebagai `compute.Backend` adalah keputusan
  T24.5 (termasuk nasib `BackendKind` yang tertutup), bukan T24.3.
- Paket baru hanya bergantung pada `src/errs`, `src/dtype`, dan
  `src/polyglot` — cukup untuk menyatakan wire, framing, dan
  negosiasi tanpa siklus dan tanpa menyentuh jalur cepat lokal sama
  sekali (tidak ada berkas `compute`/`gateway` yang berubah).

Bentuk wire sengaja sederhana dan dapat diaudit:

- Frame: `[uint32 BE headerLen][header JSON tertutup][payload]`.
  Header dan payload dibatasi `Limits` (default: header 64 KiB,
  payload utuh 64 MiB, chunk 1 MiB) **sebelum** byte dibaca ke memori.
- Payload pesan utuh yang melebihi `MaxChunkBytes` berjalan sebagai
  frame pembuka + frame `chunk` berurutan ketat (seq 0,1,2,...),
  dengan SHA-256 atas payload gabungan yang diverifikasi penerima.
  Payload per-frame dan total pesan adalah field terpisah
  (`PayloadLen` vs `TotalPayloadLen`) — bug awal implementasi yang
  mencampur keduanya tertangkap test chunked 100.000 elemen dan
  diperbaiki sebelum selesai.
- Metadata tensor wire v1 hanya **contiguous row-major**: dtype
  kanonik `src/dtype`, shape ber-rank ≤16 dengan pemeriksaan overflow
  jumlah elemen, layout kosong/`contiguous`, strides bila dinyatakan
  harus persis strides contiguous. Tensor strided ditolak eksplisit;
  itu batasan v1 yang dinyatakan, bukan perilaku diam-diam.

## 2. Handshake, negosiasi, dan autentikasi

Handshake gagal-tertutup dalam urutan tetap:

1. Frame pertama wajib `hello` dengan `ProtocolVersion` yang didukung
   paket ini. Versi lain dijawab frame error
   `protocol-version-mismatch` lalu connection ditutup (terbukti di
   `TestRawProtocolMismatchIsRejected` dengan `net.Pipe` mentah).
2. Server memverifikasi kredensial lewat callback `Authenticator`
   aplikasi. **Authenticator nil menolak semua handshake** — tidak ada
   mode tanpa autentikasi yang disediakan paket ini. Callback
   mengembalikan identitas worker; paket tidak menyimpan token.
   Pengikatan ke batas kepercayaan existing dibuktikan di test
   acceptance dengan adaptor tipis di atas
   `gateway.StaticTokenAuthenticator` (identitas `worker-1` muncul
   sebagai `Client.Identity()`), pola yang sama dapat membungkus
   `gateway.DistributedPeerAuthenticator` atau credential fleet tanpa
   perubahan protokol.
3. Server membalas `hello_ack` berisi `polyglot.Advertisement`-nya;
   client menegosiasikannya dengan `polyglot.Negotiate` terhadap
   `HostRequirements` host. Hasil incompatible menutup connection
   dengan `ErrNegotiationIncompatible` sebelum operasi apa pun
   berjalan.

Server mewajibkan himpunan handler persis sama dengan operasi yang
diiklankan (`NewServer` menolak iklan tanpa handler dan handler tanpa
iklan), sehingga "operasi yang tidak diiklankan" dan "operasi yang
tidak dapat dieksekusi" tidak bisa lagi menjadi dua keadaan yang
berbeda secara diam-diam. Tidak ada perintah arbitrer: satu-satunya
yang dapat mencapai handler adalah panggilan operasi bernama token
yang terdaftar.

## 3. Semantik panggilan: deadline, cancel, idempotensi, retry, shutdown

- **Deadline.** Client menghitung `TimeoutMillis` dari deadline ctx
  atau `RequestTimeout`; server menolak nilai di atas
  `MaxCallDuration` dan menjalankan handler dengan
  `context.WithTimeout`. Timeout ctx client menghasilkan error
  terstruktur berkode `timeout` (test `TestCallTimeout`).
- **Cancellation.** Client mengirim frame `cancel`; server
  membatalkan konteks handler dengan RequestID itu (test
  `TestCallCancellationReachesHandler` membuktikan handler melihat
  ctx batal). Cancel untuk RequestID tak dikenal diabaikan sebagai
  pesan basi, bukan kegagalan connection.
- **Idempotensi.** Hasil selesai di-cache server per
  `(operasi, requestID)` dengan batas entri dan byte (FIFO).
  Memanggil ulang requestID yang selesai mengembalikan cache tanpa
  mengeksekusi handler (test menghitung eksekusi = 1). RequestID yang
  masih berjalan dijawab `duplicate-request`; yang sedang dirakit
  dijawab sebagai pelanggaran protokol. Duplikat pada client yang sama
  ditolak lokal. Semantik ini persisnya *at-least-once dengan dedup
  penyelesaian* — bukan exactly-once: kegagalan transport di tengah
  handler dapat menjalankan handler kembali pada percobaan berikut,
  dan handler wajib dirancang idempoten terhadap itu, sebagaimana
  dinyatakan di dokumen publik.
- **Retry.** `RetryPolicy` (maks 5 percobaan, backoff eksponensial
  berbatas) hanya untuk kegagalan transport, dengan RequestID yang
  sama. Error frame terstruktur tidak pernah di-retry diam-diam.
- **Error terstruktur.** Himpunan kode tertutup (`unauthorized`,
  `protocol-version-mismatch`, `unsupported-operation`,
  `invalid-request`, `payload-too-large`, `resource-exhausted`,
  `cancelled`, `timeout`, `negotiation-incompatible`,
  `duplicate-request`, `handler-error`, `internal`) dipetakan ke
  sentinel `errs`/`context` lewat `(*Error).Unwrap`, sehingga
  `errors.Is` bekerja untuk pemanggil. Teks error handler tidak
  diteruskan ke client (hanya "operation failed") agar payload dan
  detail internal tidak bocor.
- **Graceful shutdown.** Frame `shutdown` membatalkan semua handler
  in-flight, menunggu dalam `ShutdownGrace` (default 5s), membalas
  `bye`, lalu menutup. `Client.Close` idempoten. Client hilang
  (EOF) juga membatalkan handler connection itu.

## 4. Penolakan eksplisit (acceptance item terakhir)

Terbukti oleh test: versi tak cocok (frame mentah), kredensial salah
dan authenticator nil (handshake ditolak, handler nol eksekusi),
negosiasi incompatible, operasi tak teriklankan (ditolak lokal
sebelum kirim), payload melebihi `Limits` (ditolak lokal client;
frame header raksasa ditolak `readFrame` sebelum alokasi payload),
chunk tak berurutan/digest salah/total salah (assembler), requestID
duplikat yang sedang berjalan, dan frame tak dikenal pasca-handshake
menutup connection. Pesan basi setelah panggilan selesai (hasil untuk
RequestID yang sudah berakhir) dibuang oleh reader client, bukan
disalahartikan sebagai hasil baru.

## 5. Batas yang sengaja tidak dikerjakan T24.3

- Tidak ada registrasi ke `compute.Registry` dan tidak ada keputusan
  `BackendKind` baru — milik T24.5 bersama benchmark Rust-nya.
  Protokol ini membuktikan worker lokal dapat menegosiasi dan
  mengeksekusi operasi terdeklarasi; ia tidak mengklaim manfaat
  performa apa pun.
- Tidak ada transportasi TLS/mTLS bawaan: `net.Conn` dipasok Dial
  aplikasi, sehingga TLS (atau pipe proses lokal) adalah milik
  pemanggil, pola yang sama dengan `gateway.HTTPWorkerExecutor`
  terhadap `http.Client` pemanggil.
- Tidak ada streaming hasil parsial per token/antar-chunk selain
  chunking payload utuh; streaming token adalah milik gateway.
- Kepemilikan payload lintas proses dirinci di T24.6 — paket ini
  sudah menyalin (encode/decode membuat salinan bebas alias) dan
  tidak pernah mengklaim zero-copy.

## 6. Bukti verifikasi (2026-12-09, Windows AMD64, `main`)

- `go test ./src/adapterproto/ -count=1 -v` — 16 test lulus:
  framing & assembler, validasi metadata tensor, korupsin blob,
  mismatch mentah via `net.Pipe`, eksekusi operasi `tensor.add.f32`
  lewat loopback TCP nyata, replay idempoten (eksekusi handler = 1),
  unauthorized (token salah dan authenticator nil), negosiasi gagal,
  operasi tak teriklankan, cancel dan timeout mencapai handler,
  payload raksasa, payload terchunk 100.000 elemen, dan shutdown
  teratur + Close idempoten.
- `go test ./... -count=1` — seluruh suite lulus (exit 0);
  `go vet ./...` bersih; `gofmt` bersih; semua berkas sumber < 395
  baris (terbesar `server.go` 341).
- Cross-build `CGO_ENABLED=0` linux/arm64 + windows/amd64 untuk
  `adapterproto`/`polyglot` — lulus.
- `validate-docs.ps1` — lulus (halaman usage `adapterproto` di 4
  bahasa, indeks 55 paket).
- `go test -race` **tidak** dapat dibangun di host ini: linker
  `zig cc` untuk race gagal mencari pustaka `synchronization`
  (kegagalan lingkungan host, bukan kegagalan test). Race tetap
  gerbang CI Linux; desain konkurensinya (satu reader goroutine per
  sisi, map pending/in-flight di bawah mutex, semaphore handler)
  dinyatakan sebagai batas klaim sampai CI membuktikannya.
- Jalur cepat lokal tidak berubah: tidak ada modifikasi pada
  `src/compute` atau `src/gateway` dalam pekerjaan ini (diff kumulatif
  T24.0–T24.3 hanya menyentuh paket-paket itu lewat T24.2).

## 7. Batas klaim

T24.3 membuktikan protokol wire berversi dapat menegosiasikan,
mengautentikasi, menjalankan, membatalkan, men-chunk, dan menutup
secara terbatas dengan worker lokal sungguhan. Ia tidak membuktikan
adapter Rust (T24.5), workflow Python (T24.4), kepemilikan lintas
proses penuh (T24.6), conformance lintas bahasa (T24.7), atau manfaat
performa end-to-end apa pun.
