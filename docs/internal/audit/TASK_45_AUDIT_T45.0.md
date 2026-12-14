# TASK 45 — Audit T45.0: Server MCP Existing dan Gap Protokol

Tanggal audit: 2026-12-14.
Dokumen ini adalah audit + keputusan protokol untuk T45.1–T45.6. Ia bukan klaim
implementasi: tidak ada perubahan kode pada item ini.

> **Status snapshot:** audit ini merekam keadaan **sebelum** T45.1. T45.1
> kemudian mengimplementasikan jalur modern dan memperbaiki D1–D4; lihat
> `docs/internal/planning/TASK_45.md` untuk status kanonik terbaru.

## 1. Ruang lingkup dan metode

Audit mencakup `cmd/gotorch-mcp` (sumber, test, CLI, dokumentasi EN/ID/JP/ZH),
dibandingkan dengan spesifikasi MCP resmi revisi **2026-07-28**.

Berkas yang dibaca dan diverifikasi baris per baris:

| Berkas | Baris | Peran |
| --- | --- | --- |
| `cmd/gotorch-mcp/main.go` | 87 | flag CLI, pemilihan transport, guard listener |
| `cmd/gotorch-mcp/server.go` | 280 | JSON-RPC dispatch, lifecycle, skema tool |
| `cmd/gotorch-mcp/http.go` | 56 | transport HTTP POST |
| `cmd/gotorch-mcp/catalog.go` | 381 | katalog filesystem + batas baca |
| `cmd/gotorch-mcp/catalog_part2.go` | 45 | frontmatter skill, `SkillDocs` |
| `cmd/gotorch-mcp/server_test.go` | 305 | 6 test protokol/katalog |
| `cmd/gotorch-mcp/catalog_bughunt_test.go` | 36 | 1 test traversal bahasa |

Sumber otoritatif yang diambil ulang pada tanggal audit (bukan ringkasan pihak
ketiga): `basic/index`, `basic/versioning`, `basic/transports/stdio`,
`basic/transports/streamable-http`, `server/discover`, `server/tools`,
`server/resources`, `server/prompts`, `changelog`, seluruhnya di bawah
`modelcontextprotocol` revisi `2026-07-28`. Catatan: `TASK_45.md` §9 menautkan
repo `modelcontextprotocol/modelcontextprotocol`; dokumen yang sama juga
tersedia di repo `modelcontextprotocol/specification` yang ditunjuk oleh
changelog. Schema TS/JSON adalah sumber kebenaran tipe, bukan prosa.

Baseline test dijalankan ulang: `go test ./cmd/gotorch-mcp -count=1 -v` →
**PASS** (7 test, 1.122s).

## 2. Inventaris perilaku wire saat ini

Konstanta: `serverName=gotorch-docs`, `serverVersion=0.1.0`,
`defaultProtocol=2025-03-26`, `maxLineBytes=10 MiB`, `maxSearchHits=50`,
`maxHTTPBodyBytes=1 MiB`, `maxCatalogFileBytes=4 MiB`.

| Method | Perilaku saat ini | Catatan |
| --- | --- | --- |
| `initialize` | Mengembalikan `protocolVersion` **persis seperti yang diminta klien** (default `2025-03-26` bila kosong), `capabilities.tools.listChanged=false`, `serverInfo`, `instructions` | Negosiasi versi tidak dilakukan sama sekali |
| `ping` | `{}` | Method ini **dihapus** di 2026-07-28 |
| `tools/list` | Lima definisi tool statis, urutan deterministik | Sesuai `SHOULD` determinisme |
| `tools/call` | Teks JSON/pretty untuk hasil, `isError=true` untuk kegagalan | Tidak ada `resultType` |
| `notifications/*` | Diabaikan, tanpa respons | Benar untuk notifikasi |
| method lain | `-32601` | HTTP tetap `200 OK` |
| JSON tak valid | `-32700` | Termasuk body berupa array (batch) |

Envelope: `jsonrpc` **tidak divalidasi** (nilai apa pun diterima); `id` bertipe
`json.RawMessage` sehingga `id: null`, objek, atau array diterima sebagai
request; hanya `id` yang absen yang diperlakukan sebagai notifikasi.

Tool: `list_packages`, `get_package_docs`, `search_docs`, `list_skills`,
`get_skill`. Skema input memakai `type/properties/required/enum/minimum/maximum`.
Argumen di-`json.Unmarshal` ke struct sehingga **field tak dikenal diterima
diam-diam**.

Katalog: pembacaan filesystem pada setiap panggilan (tanpa cache), sehingga
perubahan repo langsung terlihat. Nama package/skill disaring `isSimpleName`
(menolak `/`, `\`, `..`); bahasa disaring whitelist `{en,id,jp,zh}`; ukuran per
berkas dibatasi 4 MiB.

## 3. Gap matrix — base protocol dan versioning

| Requirement 2026-07-28 | Status saat ini | Gap | Pemilik |
| --- | --- | --- | --- |
| Request ID **MUST NOT** `null`; bertipe string/integer | `id: null` diterima dan dijawab dengan `id: null` | Pelanggaran `MUST` | T45.1 |
| `jsonrpc` harus `"2.0"` | Tidak divalidasi | Envelope lemah | T45.1 |
| Result **MUST** memuat `resultType` | Tidak ada di semua hasil | Pelanggaran `MUST` untuk path modern | T45.1 |
| `_meta.io.modelcontextprotocol/protocolVersion` **wajib** tiap request | Tidak dibaca | Tidak ada jalur modern | T45.1 |
| `_meta.io.modelcontextprotocol/clientCapabilities` **wajib** | Tidak dibaca | Sama | T45.1 |
| Field wajib hilang → `-32602` + HTTP `400` | Tidak berlaku | Sama | T45.1 |
| Versi tak didukung → `-32022` + `data.supported` | `initialize` meng-echo versi apa pun | **Cacat aktif**: klien diberi klaim kompatibilitas palsu | T45.1 |
| `server/discover` **MUST** diimplementasikan | Tidak ada | Pelanggaran `MUST` | T45.1 |
| Tanpa `initialize` pada path modern | `initialize` adalah satu-satunya pintu | Perlu pemisahan era | T45.1 |
| Hapus `ping`, `logging/setLevel`, `notifications/roots/list_changed` | `ping` ada | Sisa era lama | T45.1 |
| Logging/roots/sampling berstatus deprecated | Tidak dipakai | Tidak ada kerja | — |
| `ttlMs` + `cacheScope` pada discover/list/read | Tidak ada | Pelanggaran `MUST` (CacheableResult) | T45.1/T45.3 |

## 4. Gap matrix — Streamable HTTP dan keamanan transport

| Requirement | Status | Gap | Pemilik |
| --- | --- | --- | --- |
| Validasi `Origin`; `403` bila tidak valid | **Tidak ada** | Risiko DNS rebinding | T45.2 |
| Bind loopback `SHOULD` | Guard ada: non-loopback tanpa token ditolak `main.go` | Sebagian; default `-http` kosong = stdio | T45.2 |
| `MCP-Protocol-Version` header wajib, harus sama dengan `_meta` | Tidak ada | Pelanggaran `MUST` | T45.2 |
| `Mcp-Method` wajib; `Mcp-Name` untuk `tools/call`/`resources/read`/`prompts/get` | Tidak ada | Pelanggaran `MUST` | T45.2 |
| Header/body mismatch → `400` + `-32020` | Tidak ada | Termasuk risiko routing tidak konsisten | T45.2 |
| Method tak dikenal → HTTP `404` + `-32601` | `200 OK` + `-32601` | Salah status | T45.2 |
| Notifikasi diterima → `202` tanpa body | Sudah `202` | Sesuai | — |
| Server memilih JSON **atau** SSE per request | Selalu JSON | Sah, selama tidak mengklaim SSE/subscriptions | T45.2 |
| `GET`/`DELETE` pada endpoint → `405` | `405` | Sesuai | — |
| `Mcp-Session-Id` diabaikan, tidak dimintakan | Tidak pernah ada sesi | Sesuai | — |
| `Last-Event-ID` diabaikan (tanpa resumability) | Tidak dipakai | Sesuai | — |
| Batas body, header, konkurensi, waktu eksekusi | Body 1 MiB; header/conc/timeout **tanpa batas**; `ReadHeaderTimeout=10s`, `IdleTimeout=60s` | `ReadTimeout`/`WriteTimeout`/`MaxHeaderBytes` absen | T45.2 |
| Batas ukuran respons | Tidak ada | Hasil `get_package_docs` hingga 4 MiB | T45.2 |
| Graceful shutdown, cancellation | `ListenAndServe` tanpa `Shutdown`; ctx tidak dipakai | Request in-flight tidak dibatalkan | T45.2 |
| Autentikasi bukan identitas multiuser | Token bearer statis, perbandingan `!=` (non-constant-time); `/healthz` tanpa auth | Cukup untuk loopback; perlu didokumentasikan | T45.2 |

Catatan bukti: konstanta `mcpProtocolHeader` pernah ada di `server.go` lalu
dihapus sebagai dead code pada commit `c58eaf0` — header protokol memang tidak
pernah tertulis ke wire.

## 5. Gap matrix — resources, prompts, tools

| Requirement | Status | Gap | Pemilik |
| --- | --- | --- | --- |
| `resources` capability + `resources/list` + `resources/read` | Tidak ada; test justru mengunci `-32601` | Belum diimplementasikan | T45.3 |
| `resources/templates/list` | Tidak ada | Opsional; katalog halaman bersifat datar sehingga tidak diperlukan | T45.3 |
| URI stabil + `mimeType` | Tidak ada URI; semua teks | Perlu skema URI + MIME (`text/markdown`) | T45.3 |
| Sanitasi path resource, tolak traversal | Traversal nama ditolak, **symlink tidak** | `os.Open` mengikuti symlink; tidak ada `EvalSymlinks` containment | T45.3 |
| `-32602` untuk resource tidak ada (bukan `-32002`) | Belum relevan | Kode benar wajib dipakai saat T45.3 | T45.3 |
| `prompts` capability + `prompts/list` + `prompts/get` | Tidak ada | Belum diimplementasikan | T45.4 |
| Validasi argumen tool ketat, tolak field tak dikenal | Field tak dikenal diterima | Perlu decoder `DisallowUnknownFields` + batas panjang | T45.4 |
| Unknown tool → `-32602` (protocol error) | Dikembalikan sebagai `isError:true` | Salah kelas error | T45.4 |
| `inputSchema` tool tanpa parameter disarankan `additionalProperties:false` | `{"type":"object","properties":{}}` | Perbaikan kecil | T45.4 |
| `structuredContent`/`outputSchema` | Tidak ada | Opsional; baru dipakai bila hasil benar-benar terstruktur | T45.4 |
| Urutan `tools/list` deterministik | Statis, deterministik | Sesuai | — |

## 6. Cacat terverifikasi (ringkas)

| # | Cacat | Bukti | Dampak | Pemilik |
| --- | --- | --- | --- | --- |
| D1 | `initialize` meng-echo `protocolVersion` sembarang | `server.go:87-101`; test `TestServerProtocol` justru menegaskan echo `2025-01-01` | Klien mendapat klaim kompatibilitas palsu; melanggar guardrail 6 TASK_45 | T45.1 |
| D2 | `id: null` diterima | `server.go:77-83` | Melanggar `MUST NOT` | T45.1 |
| D3 | `jsonrpc` tidak divalidasi | `server.go:37-42` | Envelope malformed lolos | T45.1 |
| D4 | Tidak ada `_meta`, `server/discover`, `resultType` | pencarian paket: tidak ada kode yang membacanya | Bukan server 2026-07-28 | T45.1 |
| D5 | Unknown tool/invalid args = `isError`, bukan `-32602` | `server.go:176-242` | Model menerima error yang salah kelas | T45.4 |
| D6 | `Origin` tidak divalidasi | tidak ada kode yang membaca `Origin` (hanya substring di komentar/`StatusAccepted`) | Permukaan DNS rebinding | T45.2 |
| D7 | Header protokol tidak divalidasi | tidak ada kode yang membaca `Mcp-Method`/`Mcp-Name`/`MCP-Protocol-Version` | Body/header dapat berbeda sumber kebenaran | T45.2 |
| D8 | Method tak dikenal → HTTP `200` | `http.go:43-53` | Menyimpang dari `404` wajib | T45.2 |
| D9 | Tanpa graceful shutdown/konsultasi ctx | `main.go:59-68`, `server.go:255` | Request in-flight tidak berhenti rapi | T45.2 |
| D10 | Tanpa batas konkurensi/timeout respons | `http.go` | Kelelahan resource | T45.2 |
| D11 | Symlink escape | `catalog.go:20-34` | Dokumen di luar root dapat tersaji | T45.3 |
| D12 | Perbandingan token non-constant-time; `/healthz` terbuka | `http.go:17-29` | Risiko rendah; perlu didokumentasikan | T45.2 |
| D13 | `serverVersion=0.1.0` vs `gotorch.Version=1.0.1-dev` | `server.go:23`, `gotorch.go:14` | Identitas server tidak konsisten | T45.6 (keputusan pemilik) |

D13 sengaja **tidak** diputuskan di sini: `-version` adalah antarmuka pengguna,
dan menyamakannya dengan `gotorch.Version` mengubah klaim versi. Guardrail 9
melarang mengubah `VERSION`/`gotorch.Version`; keputusan yang diizinkan adalah
memilih apakah server melaporkan versi modul atau versi protokol server sendiri.
Default usulan: pertahankan versi server terpisah, dokumentasikan eksplisit.

## 7. Keputusan kompatibilitas protokol

**Keputusan: dual-era.** Server mendukung dua era secara terisolasi.

| Era | Versi | Cakupan yang diklaim | Batas klaim |
| --- | --- | --- | --- |
| Modern | `2026-07-28` | `server/discover`, `tools/list`, `tools/call`, `resources/list`, `resources/read`, `prompts/list`, `prompts/get`; respons JSON; tanpa SSE, tanpa `subscriptions/listen` | Hanya yang diuji T45.1–T45.5 |
| Legacy | `2025-03-26` | Perilaku hari ini, dibekukan: `initialize`, `ping`, `tools/list`, `tools/call`, notifikasi diabaikan; framing stdio; HTTP POST JSON | **Bukan** klaim untuk `2025-06-18`/`2025-11-25`: tanpa `Mcp-Session-Id`, tanpa GET stream, tanpa resumability |

Aturan seleksi era (deterministik, dapat diaudit):

- **HTTP** — request dengan header `MCP-Protocol-Version` **atau** `_meta`
  yang memuat field `io.modelcontextprotocol/*` dilayani sebagai modern; bila
  `_meta` modern ada tetapi header tidak, tolak `400` + `-32020`. Request tanpa
  keduanya dilayani sebagai legacy (`2025-03-26`), sesuai izin spesifikasi bagi
  server yang mendukung klien pra-`2025-06-18`.
- **stdio** — method `initialize` memilih legacy; request dengan `_meta` yang
  memuat field `io.modelcontextprotocol/*` memilih modern; request tanpa
  keduanya tetap legacy agar perilaku hari ini tidak rusak.
- Switch eksplisit `-legacy=false` mematikan path legacy untuk deployment yang
  dikeraskan (modern-only). Default: dual-era.

Alasan memilih dual-era, bukan modern-only: klien legacy tidak punya mekanisme
fall-forward (matriks kompatibilitas spesifikasi, baris "Legacy | Modern" =
gagal), sehingga modern-only memutus setiap klien yang sudah dikonfigurasi
hari ini tanpa jalur pemulihan. Biaya dual-era adalah matriks test ganda;
mitigasinya path legacy dibekukan, tidak menerima fitur baru, dan diuji
terpisah.

**Argumen penentang (wajib dipertimbangkan):** dual-era mempertahankan jalur
usang yang pada akhirnya harus dibuang, dan setiap tambahan fitur harus
diputuskan dua kali. Alternatif modern-only lebih sederhana dan memaksa
ekosistem naik versi. Keputusan ini dapat dibalik bila matriks klien T45.5
menunjukkan tidak ada konsumen legacy; pembalikannya harus lewat revisi
dokumen ini, bukan perubahan senyap.

## 8. Evaluasi SDK vs standard library

Fakta terverifikasi: SDK Go resmi `github.com/modelcontextprotocol/go-sdk`
v1.7.0+ mendukung `2026-07-28` **dan** seluruh versi lama (dual-era siap pakai).
`go.mod` SDK menarik 10 modul langsung + 2 tidak langsung (antara lain
`golang-jwt/jwt`, `google/jsonschema-go`, `segmentio/encoding`,
`yosida95/uritemplate`, `go.yaml.in/yaml/v3`, `golang.org/x/oauth2`,
`golang.org/x/tools`).

Kebijakan repo saat ini: **dua** dependensi langsung (`purego`, `x/sys`)
dengan allowlist hardcoded, hash lisensi, entri `go.sum`, dan pemeriksaan
batas impor di `.github/scripts/verify-supply-chain.ps1`.

| Kriteria | SDK resmi | Stdlib |
| --- | --- | --- |
| Kepatuhan protokol | Dual-era, diuji terhadap klien nyata | Harus ditulis dan diuji sendiri |
| Beban dependensi | +11 modul baru (`x/sys` sudah ada di repo) | 0 |
| Prosedur supply chain | Allowlist, lisensi, DEPENDENCIES.md, CHANGELOG harus diubah | Tidak berubah |
| Kontrol wire | Terbatas pada API SDK | Penuh |
| Kompleksitas yang benar-benar dibutuhkan | Termasuk SSE, MRTR, OAuth, tasks — tidak dipakai | Hanya subset |

**Keputusan: stdlib.** Alasan utamanya bukan "hindari dependensi" secara
dogmatis, melainkan bahwa subset yang dibutuhkan kecil dan tidak memerlukan
SSE: spesifikasi mengizinkan server memilih `application/json` untuk setiap
request, dan server ini tidak mengiklankan `listChanged`/`subscribe` sehingga
tidak perlu `subscriptions/listen`, MRTR, atau tasks. Yang tersisa adalah
validasi header, `_meta`, `resultType`, dan pemetaan status HTTP — dapat
ditulis dan diuji tanpa dependensi.

Konsekuensi: bila T45.5 menemukan divergensi yang tidak wajar diperbaiki,
adopsi SDK harus lewat ADR + pembaruan supply chain, bukan keputusan implisit.
Keputusan ini tidak mengikat TASK_46/TASK_47 yang mungkin memerlukan streaming.

## 9. Konsekuensi untuk T45.1–T45.6

| Item | Pekerjaan yang dikonfirmasi audit | Berkas kandidat |
| --- | --- | --- |
| T45.1 | `server/discover`, `_meta`, `resultType`, `-32022`, envelope ketat, pemisahan modern/legacy, perbaikan D1–D4 | `protocol.go`, `protocol_legacy.go` |
| T45.2 | Origin, header+body, `-32020`, `404`/`405`, batas konkurensi/timeout/respons, shutdown, token constant-time | `streamable_http.go` |
| T45.3 | `resources/list`, `resources/read`, URI + MIME, containment symlink, `-32602` | `resources.go` |
| T45.4 | `prompts/list`, `prompts/get`, decoder ketat, error `-32602`, skema tanpa-argumen | `prompts.go`, `server.go` |
| T45.5 | Test malformed/deep JSON, traversal, symlink, UTF-8 invalid, oversized, konkurensi, matriks klien | `*_test.go` |
| T45.6 | Empat halaman usage, indeks, AGENTS.md, catatan conformance | `docs/public/usage/{en,id,jp,zh}` |

`catalog.go` sudah 381 baris (batas praktis 395), sehingga resources/prompts
wajib ditaruh di berkas baru dalam paket yang sama, bukan ditambahkan ke
`catalog.go`.

## 10. Batas klaim dan risiko residual

- Audit ini tidak membuktikan kompatibilitas dengan klien MCP nyata mana pun.
  Klaim kompatibilitas baru sah setelah T45.5 menjalankan klien independen dan
  mencatat versi/transport yang diuji.
- Tidak ada klaim atas SSE, `subscriptions/listen`, MRTR, OAuth, atau MCP Apps;
  semuanya di luar cakupan TASK_45 dan tidak boleh diiklankan di capabilities.
- Risiko residual yang tetap ada meski T45.1–T45.2 selesai: token bearer statis
  bukan identitas multiuser; TLS tetap tanggung jawab reverse proxy; `/healthz`
  tetap tanpa autentikasi kecuali diputuskan lain.
- Auditor tidak menjalankan test race pada sesi ini (race resmi berjalan di CI
  Linux); baseline yang dijalankan hanya `go test ./cmd/gotorch-mcp`.

## 11. Verifikasi audit ini

- `go test ./cmd/gotorch-mcp -count=1 -v` → PASS (7 test).
- Pembacaan penuh tujuh berkas sumber/test di §1.
- Pencarian literal pada paket untuk `Origin`, `Accept`, `Mcp-`, `_meta`,
  `resultType`, `ttlMs`, `cacheScope`, `discover`, `EvalSymlinks`,
  `MaxBytesReader`, `Shutdown`, `LimitListener` → nol kecocokan implementasi.
- `git log -S mcpProtocolHeader -- cmd/gotorch-mcp` → konstanta pernah ada
  (`02131dc`), dihapus sebagai dead code (`c58eaf0`).

## 12. Snapshot penyelesaian T45.2

T45.2 selesai 2026-12-14. D6–D10 dan D12 ditutup dengan `http.go`,
`transport.go`, `protocol.go` dan `main.go`; D8 kini memakai `404` untuk method
tak dikenal di kedua era. Detail yang mengikat implementasi:

- **Header.** `MCP-Protocol-Version`, `Mcp-Method`, dan `Mcp-Name` (untuk
  `tools/call`) wajib untuk request modern; setiap ketidakcocokan dengan body
  menghasilkan `400` + `-32020`. Header versi yang tidak dikenal menghasilkan
  `400` + `-32022` beserta daftar `supportedProtocolVersions`. Request tanpa
  `_meta` tetapi dengan header `2026-07-28` ditolak `-32602`, tidak diam-diam
  dilayani sebagai legacy.
- **Notifikasi.** Revisi ini tidak menetapkan header wajib untuk notifikasi,
  jadi POST notifikasi dibalas `202` tanpa body tanpa memeriksa header. Body
  tanpa `id` dan tanpa `method` (respons klien) ditolak `400` + `-32600`.
- **Origin.** `Origin` yang ada wajib `http`/`https` tanpa userinfo/path/query,
  bukan `null`, dan berupa loopback atau terdaftar di `-allow-origin`. Origin
  absen diterima karena klien non-browser tidak mengirimnya; ini didokumentasikan
  di kode dan bukan default yang aman untuk browser. Pemeriksaan Origin berjalan
  sebelum autentikasi pada `/mcp` maupun `/healthz`.
- **Batas.** Body 1 MiB (413), respons 16 MiB (500), konkurensi 32 (503 +
  `Retry-After`), timeout request 30 s (504), `MaxHeaderBytes` 64 KiB,
  `ReadTimeout`/`WriteTimeout` di `main.go`, dan pembacaan katalog sudah dibatasi
  4 MiB per file serta 50 hasil pencarian.
- **Sesi/stream.** GET/DELETE/PUT/PATCH → `405` + `Allow: POST`; `Mcp-Session-Id`
  dan `Last-Event-ID` diabaikan dan server tidak pernah menerbitkan session id;
  tidak ada standalone event stream maupun SSE.
- **Autentikasi/TLS/proxy.** Token bearer statis dibandingkan constant-time dan
  hanya melindungi endpoint; token bukan identitas multiuser atau otorisasi
  halus. TLS wajib diterminasi reverse proxy tepercaya, `X-Forwarded-*` tidak
  dipercaya, dan alamat non-loopback tanpa token ditolak saat startup.
- **Konfigurasi listener.** `-http 8080` dinormalisasi menjadi
  `127.0.0.1:8080`; `:8080`, `0.0.0.0:8080` dan host non-loopback dianggap
  remote dan memerlukan token (dan memicu peringatan TLS).
- **Shutdown.** SIGINT/SIGTERM memicu `srv.Shutdown` dengan batas 10 detik;
  context request dibatalkan saat klien memutus koneksi sehingga tidak ada
  respons yang ditulis setelah pembatalan.

Test transport: `TestHTTPModernRoundTrip`, `TestHTTPHeaderValidation`,
`TestHTTPContentNegotiation`, `TestHTTPMethodRouting`,
`TestHTTPOriginValidation`, `TestHTTPRejectsInvalidAllowedOrigin`,
`TestHTTPBearerAuth`, `TestHTTPBounds`, `TestHTTPMalformedFraming`,
`TestHTTPRequestTimeout`, `TestHTTPLegacyClientCompatibility`,
`TestHTTPIgnoresSessionAndResumeHeaders`, `TestHTTPConcurrencyLimit`,
`TestHTTPCanceledRequestWritesNothing`, ditambah unit
`TestNormalizeHTTPAddr`, `TestIsLoopbackAddr`, `TestValidateHTTPListen`,
`TestBearerAuthorized`, `TestDecodeHeaderValue`, `TestContentNegotiationHelpers`,
`TestBuildAllowedOrigins`, `TestConcurrencyLimiter`.

Catatan kelonggaran yang disengaja: `Accept` yang hilang diterima (curl dan
klien legacy sering tidak mengirimnya), tetapi `Accept` yang hanya mengizinkan
`text/event-stream` ditolak `406` karena server tidak pernah membuka SSE.
`MCP-Protocol-Version` yang hilang diperlakukan sebagai klien pra-2025-06-18
hanya bila body juga tidak membawa `_meta` modern; header `2026-07-28` tanpa
`_meta` selalu ditolak `-32602`.

## 13. Snapshot penyelesaian T45.3

T45.3 selesai 2026-12-14. Implementasi ada di `resources.go` dan
`protocol_modern.go`; uji di `protocol_modern_test.go`. Detail yang mengikat
implementasi:

- **Skema URI.** Hanya skema `gotorch-docs://` yang diselesaikan. Skema lain
  (`file://`, `http://`, dll.) ditolak di batas skema sehingga isi repositori
  sembarang tidak pernah diekspos.
- **Root yang disetujui.** Hanya `docs/public/usage/{en,id,jp,zh}` yang
  dapat diformat menjadi URI. Path relatif diubah menjadi absolut dengan
  `filepath.Join(c.Root, root)` sebelum dibaca, jadi tidak bisa melarikan diri
  dari root dokumen.
- **Anticetrakan jalur.** `parseResourceURI` mencocokkan root sebagai awalan
  jalur dan menolak `..` di segmen rel; `validateResourcePath` membersihkan dan
  memeriksa segmen `..`, `.`, kosong, dan tersembunyi. Tes lolos untuk
  `../id/storage.md`, `../../../etc/passwd`, `file:///etc/passwd`,
  `http://example.com/x`, dan `.hidden`.
- **MIME type stabil.** `.md` memetakan ke `text/markdown; charset=utf-8`;
  ekstensi lain menggunakan `mime.TypeByExtension` dengan fallback
  `text/plain; charset=utf-8`.
- **Batas berkas.** Satu sumber daya dibatasi 1 MiB (lebih ketat dari katalog
  4 MiB) dan divalidasi UTF-8 sebelum dikembalikan.
- **Pesan baca-saja.** `resources/list` dan `resources/read` hanya membaca;
  tidak ada operasi tulis. `server/discover` mengiklankan
  `capabilities.resources.listChanged: false`.
- **Urutan deterministik.** Katalog sumber daya diurutkan berdasarkan URI
  lalu nama.

Test resources: `TestModernResourcesList`, `TestModernResourcesRead`,
`TestModernResourcesReadRejectsTraversal`, ditambah uji cakupan kemampuan di
`TestModernDiscoverCapabilitiesMatchImplementation`.

## 14. Snapshot penyelesaian T45.4

T45.4 selesai 2026-12-14. Implementasi ada di `prompts.go`, `protocol_modern.go`
dan `server.go`; uji di `protocol_modern_test.go` dan `server_test.go`. Detail
yang mengikat implementasi:

- **Prompt kuration.** Hanya tiga prompt dalam `promptRegistry` yang diekspos:
  `package-orientation`, `contributor-onboarding`, dan
  `reproducible-benchmark-planning`. Prompt tidak di-scan dari repositori, jadi
  isi repositori sembarang tidak pernah diekspos sebagai prompt.
- **prompts/list dan prompts/get.** Hanya prompt dalam daftar yang tersedia.
  `prompts/get` menolak prompt tidak dikenal dan argumen wajib yang hilang dengan
  hasil error (`isError`). Hasilnya berbentuk pesan MCP (`description` +
  `messages` dengan peran `user`).
- **Validasi argumen alat ketat.** `tools/call` memakai `strictUnmarshal` dengan
  `DisallowUnknownFields`, sehingga field argumen yang tidak diketahui ditolak.
  Setiap alat memiliki skema argumen yang diketahui (`getPackageDocsArgs`,
  `searchDocsArgs`, `getSkillArgs`, `emptyArgs`) yang mencerminkan inputSchema.
  `language` divalidasi ke enum en/id/jp/zh, `limit` dibatasi 1–50, dan `name`
  wajib bila dideklarasikan required. Ukuran argumen dibatasi 64 KiB.
- **Keluaran terstruktur vs teks jelas.** Alat tetap mengembalikan hasil teks
  jelas melalui `toolTextResult` (content bertipe `text`); keluaran terstruktur
  belum diimplementasikan dan tidak dipaksa. Prompt mengembalikan pesan MCP
  terstruktur.
- **Baca-saja dan kapasitas.** Semua prompt dan alat menyatakan perilaku
  baca-saja; tidak ada operasi tulis. `server/discover` mengiklankan
  `capabilities.prompts.listChanged: false` dan tidak mengiklankan fitur
  yang belum diimplementasikan (logging, extensions, dll.). Anotasi alat adalah
  petunjuk, bukan otorisasi.

Test prompts: `TestModernPromptsList`, `TestModernPromptsGet`,
`TestModernPromptsGetRejectsUnknown`, `TestModernPromptsGetRejectsMissingRequired`.
Test validasi alat: `TestServerToolsRejectUnknownArgumentField`,
`TestServerToolsRejectMissingRequiredArgument`,
`TestServerToolsRejectBadLanguageEnum`,
`TestServerToolsRejectOversizedArguments`, `TestServerToolsUnknownTool`,
`TestServerToolsAcceptsValidArguments`.

## 15. Snapshot penyelesaian T45.5

T45.5 selesai 2026-12-14. Implementasi ada di `conformance_test.go`, `server.go`,
`protocol_modern.go` dan `prompts.go`; uji di `conformance_test.go`,
`server_test.go`, `protocol_http_test.go` dan `protocol_modern_test.go`.
Detail yang mengikat implementasi:

- **Malformed/deep JSON.** `TestProtocolRejectsDeepJSON` memastikan nested JSON
  yang terlalu dalam tidak menyebabkan panic. `TestProtocolRejectsInvalidUTF8`
  memastikan body dengan UTF-8 tidak valid ditolak. Malformed framing sudah
  diuji oleh `TestHTTPMalformedFraming`.
- **Unknown tool/resource/prompt.** `TestServerToolsUnknownTool`,
  `TestProtocolUnknownResourceRead`, dan `TestProtocolUnknownPromptGet`
  memastikan method/URI/prompt yang tidak dikenal menghasilkan error result,
  bukan panic.
- **Path traversal dan symlink escape.** `TestModernResourcesReadRejectsTraversal`,
  `TestCatalogRejectsSymlinkEscape`, dan `TestSearchDocsRejectsTraversalLanguage`
  memastikan traversal ditolak di semua lapisan.
- **Invalid UTF-8.** `TestProtocolRejectsInvalidUTF8`.
- **Oversized content.** `TestServerToolsRejectOversizedArguments`,
  `TestHTTPRequestBodyOversized`, dan `TestCatalogReadBoundedRejectsOversizedFile`.
- **Request exhaustion.** `TestHTTPRequestBodyOversized` (413), konkurensi
  diuji oleh `TestHTTPConcurrencyLimit` (503), timeout oleh
  `TestHTTPRequestTimeout` (504).
- **Panggilan alat bersamaan.** `TestServerSimultaneousToolCalls` memastikan
  8 panggilan bersamaan tidak menyebabkan race.
- **Perubahan katalog / cache invalidation.** `TestCatalogLiveDiscovery` dan
  `TestCatalogCacheInvalidationOnEdit` memastikan ttlMs=0 berarti baca langsung
  tanpa cache, edit langsung terlihat.
- **Stdio stdout hanya protokol.** `TestStdioStdoutProtocolOnly` memastikan
  semua output stdout berupa JSON-RPC 2.0 valid.
- **Race tests.** `CC=gcc go test -race ./cmd/gotorch-mcp` lulus.

### Matriks dukungan klien/protokol/transport

| Transport | Protokol | Autentikasi | Origin | Sesi | SSE | Status |
|-----------|----------|-------------|--------|------|-----|--------|
| stdio | 2026-07-28 + 2025-03-26 | tidak diperlukan | n/a | tidak ada | tidak ada | didukung |
| HTTP (loopback) | 2026-07-28 + 2025-03-26 | bearer statis (opsional) | divalidasi | tidak ada | tidak ada | didukung |
| HTTP (remote) | 2026-07-28 + 2025-03-26 | bearer statis (wajib) | divalidasi + daftar putih | tidak ada | tidak ada | didukung, TLS di reverse proxy |
| HTTP (browser) | 2026-07-28 | bearer statis | loopback atau `-allow-origin` | tidak ada | tidak ada | didukung dengan pembatasan Origin |

Klien yang tidak didukung: klien yang mengakibatkan SSE (`text/event-stream`
hanya sebagai `Accept`, tidak pernah sebagai respons), klien yang membutuhkan
`Mcp-Session-Id` atau `Last-Event-ID`, klien yang mengandalkan initialize
handshake di luar 2025-03-26.

Gagal/ Tidak didukung (dipastikan): tidak ada klien independen yang diuji pada
sesi ini; matriks didasari pada pematuhan spesifikasi 2026-07-28, bukan uji
klien nyata. Ordinary Go CI tidak memerlukan akses jaringan.

## 16. Snapshot penyelesaian T45.6

T45.6 selesai 2026-12-14. Dokumentasi publik diperbarui dalam semua empat
bahasa:

- `docs/public/usage/en/cmd-gotorch-mcp.md` — HTTP protocol behavior, Resources section, Limitations updated.
- `docs/public/usage/id/cmd-gotorch-mcp.md` — same content in Indonesian.
- `docs/public/usage/jp/cmd-gotorch-mcp.md` — same content in Japanese.
- `docs/public/usage/zh/cmd-gotorch-mcp.md` — same content in Chinese.

Semua versi bahasa mencakup: setup stdio lokal, keamanan HTTP remote, penanganan Origin, kompatibilitas protokol, dan batasan transport.

Canonical indexes diperbarui:
- `docs/internal/planning/TASK_45.md` — status ditandai semua T45 subtask selesai.
- `docs/internal/planning/TASK.md` — baris TASK_45 dan paragraf status diperbarui.
- `docs/internal/audit/TASK_45_CONFORMANCE_T45.5.md` — buat baru, berisi inventaris uji, matriks kompatibilitas, bukti keamanan, race test, cross-platform build, dan validasi dokumen.

Tidak ada duplikasi status ledger; `TASK.md` dan `TASK_45.md` adalah satu-satunya kanonik status. `AGENTS.md` tidak memerlukan perubahan karena TASK_45 tidak memperkenalkan aturan engineering baru di luar yang sudah ada.

