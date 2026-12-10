# Audit T24.6 — Batas Kepemilikan, Memori, dan Keamanan Lintas Proses

Tanggal: 2026-12-09. Scope: implementasi T24.6 (P28-007) sebagai
pengetatan terukur di atas T24.1–T24.5, bukan subsistem baru. Status
tugas tetap di `TASK.md` dan `TASK_24.md`.

## 1. Kepemilikan, mutabilitas, lifetime, copy/borrow

Aturan yang dispesifikasikan dan ditegakkan kode pada setiap batas:

| Batas | Pemilik sebelum | Yang terjadi saat menyeberang | Pemilik sesudah |
| --- | --- | --- | --- |
| Produser → registry | Produser (berkasnya) | Import menyalin ke staging, verifikasi digest, publish atomik ke CAS direktori model; kegagalan tidak mempublikasikan apa pun | Registry (salinan terpublikasi + `registry-manifest.json`) |
| Nilai manifest Go | Satu pihak | `Clone()` menyalin slice, shape, map special-token, dan laporan konversi; tidak ada aliasing antar-clone (terbukti test clone dalam) | Penerima clone |
| Host → worker (input) | Pemanggil (`compute.Argument` storage) | `RemoteBackend` membaca byte storage ke salinan baru; `adapterproto` mengenkode salinan itu ke blob wire kedua; storage pemanggil tidak pernah ditahan melewati `Execute` (kontrak `compute.Invocation` yang ada) | Server (buffer assembly sendiri) |
| Worker → host (hasil) | Server handler (payload Go/Rust) | Hasil dienkode blob, ditransfer, di-decode menjadi salinan bebas alias dari blob sumber (terbukti test mutasi blob), lalu `RemoteBackend` menulisnya ke storage output pemanggil | Pemanggil |
| Cache idempotensi | Server | Entri adalah byte hasil terenkode yang disalin saat lookup; eviksi FIFO berbatas entri+byte | Server |

Mutabilitas: payload wire tidak pernah ditulis di tempat oleh
penerima; handler menerima `[]TensorPayload` milik server untuk
durasi panggilan itu dan tidak boleh menahannya melewati return
(kontrak handler yang sama dengan `compute.Backend`). Byte order v1
adalah **little-endian**, alignment wire adalah 1 byte (decoder
membaca unaligned: Go via `binary.LittleEndian`, Rust via
`from_le_bytes` atas potongan)]. `compute.RemoteBackend` menolak
host big-endian di `Supports` (jatuh ke fallback) sampai konversi
byte-order eksplisit ada — pengaman spesifikasi, bukan jalur yang
diperkirakan pernah menolak di platform yang didukung GoTorch
(amd64/arm64 keduanya little-endian).

Tidak ada asumsi zero-copy atau shared-memory di lapisan mana pun;
setiap transfer di atas adalah copy terukur dan biayanya sudah
termasuk dalam angka benchmark T24.5. Memori terpetakan/residen
load model adalah milik TASK_15 dan tidak diubah oleh T24.6.

## 2. Batas resource (inventaris penegakan)

Semua batas ditegakkan sebelum alokasi atau eksekusi yang
dilindungi:

- **Artefak/manifest**: ukuran berkas manifest 1 MiB, batas per-field
  T24.2, kebijakan impor (file/byte/origin), digest diverifikasi
  terhadap staging sebelum publish.
- **Negosiasi**: batas token/jumlah/versi `src/polyglot`
  (`MaxOperations`, `MaxProtocolVersions`, dst), advertisement tak
  valid menjadi incompatible, bukan kepercayaan parsial.
- **Protokol**: header ≤64 KiB dan payload frame ≤64 MiB default
  dibaca dari wire; total payload terchunk ≤ `MaxPayloadBytes`
  ditegakkan assembler sebelum buffer tumbuh melebihi batas (perbaikan
  review pasca-T24.3: sebelumnya hanya total yang dideklarasikan
  yang diperiksa); tensor ≤1024/rank≤16/dimensi≤2^31 dengan cek
  overflow; konkurensi handler ≤ `MaxConcurrentCalls`; panggilan
  pending client ≤ `MaxPendingCalls` (baru, default 64, ditolak lokal
  sebagai resource-exhausted); handshake dan durasi panggilan
  berdeadline (`HandshakeTimeout`, `MaxCallDuration`); cache
  idempotensi berbatas entri dan byte.
- **Eksekusi**: semaphore server menolak panggilan berlebih sebagai
  `resource-exhausted`, bukan antrean tak berbatas.

## 3. Input tak tepercaya: validasi sebelum alokasi/eksekusi

Artefak (manifest field-tertutup, digest/size/path), pesan worker
(header tertutup, kind tertutup, urutan chunk ketat, digest payload,
range offset/length tensor diperiksa sebelum slice), dan output
eksternal (metadata hasil divalidasi backend terhadap metadata output
yang diharapkan sebelum satu byte pun ditulis) semuanya
diperlakukan sebagai data tak tepercaya. Pelanggaran urutan/total/
digest pada protokol membunuh connection itu (fail-closed), bukan
memperbaiki diam-diam.

## 4. Kredensial, tenant, redaksi, audit

- **Kredensial**: handshake adalah satu-satunya tempat kredensial
  muncul; authenticator adalah callback aplikasi ke batas kepercayaan
  yang ada (gateway `WorkerAuthenticator`/kredensial fleet), dan
  authenticator nil menolak semua handshake. Kredensial tidak pernah
  dicatat, tidak pernah di-echo di pesan error (test regresi memeriksa
  string rahasia tidak muncul di error), dan tidak pernah diteruskan
  ke handler.
- **Tenant/correlation**: dibaca dari `observability.Correlation`
  TASK_21 (`CorrelationFromContext`) — bukan sistem konteks kedua —
  divalidasi sebagai token protokol sebelum kirim dan sebelum
  eksekusi, lalu diserahkan ke handler sebagai atribusi. Tenant
  **bukan** bukti izin: tidak ada keputusan otorisasi di paket ini
  yang memakainya. Handler/aplikasi yang memutuskan kebijakan
  tenant-nya sendiri, sama seperti di gateway.
- **Isolasi cache**: kunci cache idempotensi kini terikat
  `(identitas terautentikasi, tenant, operasi, requestID)`. Sebelum
  T24.6 kunci hanya `(operasi, requestID)` pada cache level server —
  dua principal berbeda yang memakai requestID sama dari connection
  berbeda dapat menerima hasil cache principal pertama. Itu celah
  lintas-principal nyata yang ditutup T24.6 dan dibuktikan test:
  principal kedua mengeksekusi handler lagi, replay principal yang
  sama tetap cache hit, dan perubahan tenant mengeksekusi lagi.
- **Redaksi**: pesan error protokol adalah string tetap berbatas 256
  byte; teks error handler diganti generik (`handler-error`) agar
  detail internal/payload tidak bocor ke client.
- **Audit**: paket protokol tidak menulis log apa pun secara
  bawaan — tidak ada permukaan log baru. Identitas terautentikasi,
  tenant, dan correlation tersedia di `Call` untuk audit aplikasi,
  dan sistem audit existing (gateway/fleet `src/audit` hash-chain)
  tetap sumber kebenarannya. Ini dinyatakan sebagai batas, bukan
  diklaim sebagai fitur audit baru.

## 5. Pembebasan resource saat cancel/gagal

Cancel ctx pemanggil mengirim frame cancel dan menghapus state
pending; timeout membedakan `timeout` dari `cancelled`. Connection
hilang membatalkan semua handler di sisi server dan menggagalkan
semua pending di sisi client (error transport, dapat di-retry
terbatas). Shutdown teratur membatalkan in-flight dan menunggu dalam
grace sebelum connection ditutup. Storage `compute` tetap milik
pemanggil sepanjang waktu; backend remote tidak menahan handle
melewati `Execute`. Tidak ada jalur di atas yang menyerahkan data
satu panggilan/tenant ke panggilan lain.

## 6. Bukti verifikasi (2026-12-09, Windows AMD64, `main`)

- Test baru T24.6 lulus: propagasi tenant/correlation/identitas ke
  handler; isolasi cache lintas identitas dan lintas tenant;
  `MaxPendingCalls` menolak panggilan kedua saat satu panggilan hang
  berjalan; kredensial salah tidak muncul di teks error; decode
  tensor bebas alias dari blob sumber.
- Test regresi review yang menyertai T24.6 juga lulus: Connect
  konkuren satu connection, assembler menolak total di luar limit,
  resolusi opset hanya domain default, impor menolak bentrok nama
  `registry-manifest.json`, perkalian dimensi Rust ter-check,
  differential Rust 96×96 acak dalam toleransi.
- `go test ./src/adapterproto/ ./src/polyglot/ ./src/registry/
  ./src/fleet/ ./src/compute/` — lulus pada sesi ini.
- `go test ./... -count=1` — suite penuh lulus (exit 0);
  `go vet ./...` bersih; `validate-docs.ps1` lulus.
- Race tetap tidak tersedia di host ini (linker untuk race gagal
  sebagaimana dicatat di audit T24.3/T24.5); gerbang race adalah CI
  Linux. Desain konkurensi yang relevan dengan T24.6 (satu reader
  goroutine per sisi, map di bawah mutex, kunci connect baru) adalah
  bagian yang paling diuntungkan CI race tersebut.

## 7. Batas klaim

T24.6 membuktikan batas kepemilikan, resource, dan keamanan dari
seluruh permukaan polyglot yang dibangun T24.1–T24.5 dispesifikasikan,
ditegakkan sebelum alokasi/eksekusi, dan teruji untuk jalur
malformed/oversized/stale/unauthorized serta cancel/gagal. Ia tidak
membuktikan: kebijakan tenant milik aplikasi (handler harus
menegakkannya sendiri), audit durable baru (sistem existing tetap
dipakai), konversi byte-order untuk host big-endian, zero-copy apa
pun, atau conformance lintas bahasa penuh (T24.7).
