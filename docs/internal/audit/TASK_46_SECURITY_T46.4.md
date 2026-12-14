# TASK 46 — Keamanan T46.4: Autentikasi, Otorisasi, dan Audit

Tanggal: 2026-12-14.
Dokumen ini mencatat batas autentikasi/otorisasi/audit yang benar-benar ter-wire untuk alat runtime MCP setelah T46.4, beserta risiko residualnya. Ia bukan klaim bahwa permukaan runtime siap produksi tanpa review maintainer per-alat (TASK_46 Definition of Done).

## 1. Model principal

Principal pemanggil terverifikasi direpresentasikan sebagai `RuntimeCaller{Principal, Roles, Authenticated}` yang disebarkan melalui context oleh transport. Header yang dikirim pemanggil sendiri tidak pernah dipercaya menjadi principal.

Konfigurasi operator (`CallerIdentityConfig`) mendefinisikan daftar `CallerPrincipal{ID, Roles, TokenEnv}`:

- `ID` adalah slug lowercase terbatas (maks 64 byte), unik dalam daftar (maks 256 principal). Validasi startup menolak ID duplikat/tidak valid.
- `Roles` dibandingkan persis dengan `ToolPolicy.AuthorizedRoles`; alat tanpa role yang cocok ditolak (default deny).
- `TokenEnv` hanya menamai variabel lingkungan. Nilai token tidak pernah ditulis di berkas konfigurasi, status aman, log, atau respons.

## 2. Precedensi autentikasi HTTP

Pada setiap request HTTP, setelah validasi Origin TASK_45, transport menerima request bila salah satu berlaku:

1. Bearer token transport statis TASK_45 (`-token`/`GOTORCH_MCP_TOKEN`) cocok — perilaku lama dipertahankan (termasuk loopback tanpa token), tetapi **tidak dengan sendirinya memberikan principal**.
2. Bearer token cocok dengan snapshot token principal (perbandingan constant-time atas seluruh entri) — request terikat pada principal tersebut.

Principal kemudian diturunkan dengan precedensi:

1. Bearer token principal (jalur 2 di atas).
2. `TrustedHeader` yang secara eksplisit dinamai `CallerIdentity.TrustedHeader` pada konfigurasi operator (mis. header yang disetel reverse proxy tepercaya), hanya dicocokkan terhadap ID principal terkonfigurasi. Tanpa konfigurasi tersebut, header tidak pernah dipercaya.

Konsekuensi yang diuji end-to-end:

- Token transport lama yang valid memberi akses alat dokumentasi, tetapi panggilan alat runtime ditolak generik karena tidak ada principal.
- Token salah ditolak HTTP 401 sebelum dispatch.
- Principal terverifikasi dengan role viewer melewati autentikasi transport tetapi ditolak otorisasi alat secara generik.
- Trusted header dengan ID tak dikenal ditolak generik; header hanya dibaca setelah autentikasi transport lolos.

Catatan kejujuran: `CallerIdentity.RequireAuthenticated` dipertahankan untuk kompatibilitas konfigurasi, tetapi alat runtime selalu mensyaratkan pemanggil terautentikasi terlepas dari nilainya. `false` tidak pernah membuka akses.

## 3. Rotasi token dan reload konfigurasi

Token principal diresolusi dari environment **tepat sekali saat startup** (`resolveRuntimePrincipals`) dan disimpan sebagai snapshot di memori proses. Mengubah environment setelah startup tidak mengubah snapshot. Oleh karena itu rotasi token dan perubahan konfigurasi principal membutuhkan **restart terkontrol proses**; perilaku ini dibuktikan uji (`TestResolveRuntimePrincipalsSnapshotRestartSemantics`: token lama tetap valid dari snapshot, token baru ditolak sampai resolusi ulang).

Principal yang variabel `TokenEnv`-nya kosong/tidak diatur tidak dapat terautentikasi lewat bearer, tetapi tetap dapat diidentifikasi lewat `TrustedHeader` terkonfigurasi atau caller ID stdio (di bawah), selalu dengan role dari konfigurasi.

## 4. Transport stdio

Stdio TASK_45 tidak memiliki autentikasi. Secara default stdio **tidak memiliki principal**, sehingga alat runtime yang dipanggil lewat stdio ditolak fail-closed sementara alat dokumentasi tetap bekerja.

Operator yang secara eksplisit mengendalikan environment proses anak dapat menyetel `GOTORCH_MCP_STDIO_CALLER` ke ID principal terkonfigurasi; hanya ID yang cocok dengan principal terkonfigurasi yang menghasilkan caller ber-role. Batas kepercayaan ini dinyatakan eksplisit: pihak yang dapat menyetel environment proses anak sudah mengendalikan proses tersebut, jadi mekanisme ini bukan kontrol akses multi-pengguna.

## 5. Kuota dan isolasi pemanggil

- Inferensi terbatasi ditegakkan per-principal pada limiter admission (konkurensi per pemanggil, total, dan panggilan per menit) yang dikunci oleh `RuntimeCaller.Principal`; principal kosong ditolak fail-closed sebelum admission.
- Tidak ada run registry atau hasil asinkron (keputusan T46.0), sehingga tidak ada akses hasil antar-pemanggil yang perlu diisolasi: setiap panggilan sinkron mengembalikan hasilnya hanya kepada pemanggilnya. Klausa akses run/hasil antar-pemanggil tidak berlaku pada tranche sinkron ini.
- Alat inspeksi dibatasi policy per-alat, batas inventaris/output, dan audit; kuota numerik khusus inspeksi tidak ditambahkan karena biayanya dibatasi oleh cap tersebut (boundary dinyatakan, bukan disembunyikan).

## 6. Audit

Setiap panggilan alat runtime (diizinkan maupun ditolak) memancarkan maksimal satu record `observability.LogRecord` TASK_21 melalui `observability.Logger`, yang selalu meredaksi sebelum sink dan tidak pernah mengganggu panggilan bila sink gagal.

Bentuk record:

- `msg=runtime_tool.audit`, `component=gotorch-mcp-runtime` (validasi komponen TASK_21 hanya mengizinkan huruf kecil, digit, `_`, `-`), stage tertutup `tool.execute`.
- Phase/kategori/level dipetakan dari hasil panggilan: sukses=`finish`/`none`/`info`; unauthorized=`error`/`unauthorized`; admission=`error`/`resource_exhausted`; timeout=`error`/`deadline_exceeded`; cancelled=`cancelled`/`cancelled`; invalid=`error`/`invalid_argument`; lainnya=`error`/`internal` (level melalui `LevelForOutcome` TASK_21).
- Fields hanya skalar metadata: `tool`, `decision` (`allowed`/`denied`), `reason` stabil, `principal` (ID terkonfigurasi, bila terautentikasi), `alias` (hanya bila alias valid dan terdaftar di allowlist operator), `tokens_generated` (inferensi sukses). Korelasi membawa `ModelID`/`ModelRevision` dari allowlist untuk alias yang dikenal. `DurationMS` mengukur panggilan handler.
- Tidak pernah dicatat: prompt, teks completion/output, token bearer, header mentah, jalur berkas, atau teks error backend. Alias tak dikenal/tidak valid tidak dicatat.
- Sink produksi di `main.go` adalah `observability.JSONSink` ke stderr dengan level minimum `info`; statistik penolakan TASK_21 tetap tersedia untuk diagnosis operator.

Audit divalidasi dengan sink penangkap pada uji HTTP end-to-end, termasuk asersi bahwa prompt, output model, dan nilai token tidak muncul dalam record yang ter-encode.

## 7. Risiko residual dan batas klaim

- `TrustedHeader` hanya seaman reverse proxy yang menyetelnya. Deployment yang mengekspos header tersebut ke klien tak tepercaya menghapus batas ini; dokumentasi operasional (T46.6) wajib menyatakan syarat proxy tepercaya.
- Token principal berada di memori proses dan environment proses; siapa pun yang membaca environment proses anak pada host bersama sudah berada di dalam batas kepercayaan yang sama dengan mekanisme env stdio.
- Token transport statis TASK_45 tetap bukan identitas multi-pengguna dengan sendirinya; ia hanya membuka alat dokumentasi kecuali disertai principal terpisah.
- ID principal dan alias muncul di audit sebagai metadata operator. Keduanya adalah identifier konfigurasi operator, bukan rahasia, tetapi deployment yang menganggapnya sensitif harus memperlakukan log audit sebagai data internal.
- Audit lokal ke stderr bukan ekspor telemetri: integrasi observabilitas MCP read-only adalah milik TASK_47 dan tidak diimplementasikan di sini.
- Alat runtime tetap default-off; dokumen ini tidak menyetujui alat apa pun untuk produksi. Review maintainer per-alat tetap wajib (TASK_46 Definition of Done).
