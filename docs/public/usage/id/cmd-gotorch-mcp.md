# Executable `cmd/gotorch-mcp`

> Status: `Implemented` · Path: `cmd/gotorch-mcp/main.go`

## Ringkasan

Server MCP (Model Context Protocol) baca-saja yang menyajikan dokumentasi
GoTorch di repo ini ke agent MCP mana pun, per package: daftar package
beserta import path dan bahasa dokumentasi yang tersedia, dokumentasi usage
lengkap per package/executable, pencarian substring pada docs usage, dan
skill agent repo di `.agents/skills/`.

Server berjalan dalam dua transport agar dokumentasi yang sama tersedia
offline/local maupun online/remote:

- **stdio (default)** — agent menjalankan proses ini secara lokal; tanpa jaringan.
- **HTTP** — endpoint JSON-RPC `POST /mcp` (plus `/healthz`) untuk agent
  remote, opsional dilindungi bearer token statis. Terminasi TLS di reverse
  proxy Anda untuk penggunaan yang menghadap internet.

## Pemakaian

Konfigurasi agent lokal (offline), bentuk klien MCP generik:

```json
{
  "mcpServers": {
    "gotorch-docs": {
      "command": "go",
      "args": ["run", "./cmd/gotorch-mcp"]
    }
  }
}
```

Flag dan environment:

```bash
go run ./cmd/gotorch-mcp                          # stdio, root docs = cwd
go run ./cmd/gotorch-mcp -root /path/to/repo      # root docs eksplisit
GOTORCH_DOCS_ROOT=/path/to/repo go run ./cmd/gotorch-mcp
go run ./cmd/gotorch-mcp -http 127.0.0.1:8080     # HTTP di /mcp + /healthz
GOTORCH_MCP_TOKEN=secret go run ./cmd/gotorch-mcp -http 127.0.0.1:8080
go run ./cmd/gotorch-mcp -version
```

Flag dan environment:

```bash
go run ./cmd/gotorch-mcp                          # stdio, root docs = cwd
go run ./cmd/gotorch-mcp -root /path/to/repo      # root docs eksplisit
GOTORCH_DOCS_ROOT=/path/to/repo go run ./cmd/gotorch-mcp
go run ./cmd/gotorch-mcp -http 127.0.0.1:8080     # HTTP di /mcp + /healthz
go run ./cmd/gotorch-mcp -http 8080               # port-only juga bind 127.0.0.1
GOTORCH_MCP_TOKEN=secret go run ./cmd/gotorch-mcp -http 127.0.0.1:8080
go run ./cmd/gotorch-mcp -http 127.0.0.1:8080 -allow-origin https://app.example.com
go run ./cmd/gotorch-mcp -version
```

Nilai port-only `-http` bind ke loopback. Alamat lain (`:8080`,
`0.0.0.0:8080`, hostname, atau IP LAN) dianggap remote, memerlukan
`GOTORCH_MCP_TOKEN`/`-token` yang non-kosong, dan mencatat peringatan TLS. Klien
remote mengirim `Authorization: Bearer <token>` bila token diatur.

### Perilaku protokol HTTP

Endpoint berbicara MCP `2026-07-28` (stateless, per-request `_meta`) dan
jalur legacy `2025-03-26` yang dibekukan. Tidak ada sesi, `Mcp-Session-Id`,
stream GET mandiri, atau respons SSE.

- Permintaan modern harus mengirim `MCP-Protocol-Version: 2026-07-28`,
  `Mcp-Method`, dan `Mcp-Name` untuk `tools/call`; header dibandingkan dengan
  body, ketidakcocokan adalah `400` + `-32020`. `_meta` yang hilang adalah
  `400` + `-32602`; versi yang tidak didukung adalah `400` + `-32022` dengan
  daftar versi yang didukung.
- Klien `initialize` legacy boleh menyelimuti header; `MCP-Protocol-Version`
  yang hilang diperlakukan sebagai traffic pra-`2025-06-18` hanya bila body
  tidak membawa `_meta` modern.
- `Content-Type: application/json` diperlukan, dan `Accept` harus mengizinkan
  JSON. Klien hanya-SSE ditolak dengan `406` karena server selalu menjawab
  dengan satu objek JSON.
- `Origin` divalidasi sebelum autentikasi. Nilai `Origin` yang ada harus
  loopback atau terdaftar dengan `-allow-origin`; `null`, `file://`,
  path-bearing, dan origin tidak dikenal mendapatkan `403`. `Origin` yang
  hilang diterima untuk klien non-browser seperti agen CLI — browser selalu
  mengirimnya, jadi ini bukan pengesahan keamanan browser.
- Notifikasi diterima dengan `202` dan body kosong. GET/DELETE/PUT/PATCH
  mengembalikan `405` dengan `Allow: POST`. Body melebihi 1 MiB adalah `413`,
  respons melebihi 16 MiB ditolak, timeout permintaan 30 s, dan excess
  concurrency mengembalikan `503` dengan `Retry-After`.


## Sumber daya

Server mengekspos sumber daya MCP baca-saja untuk dokumentasi usage yang
disetujui, ditemukan secara langsung dari `docs/public/usage/{en,id,jp,zh}`:

| Pola URI sumber daya | Tujuan |
| --- | --- |
| `gotorch-docs://docs/public/usage/{lang}/{name}.md` | Markdown lengkap satu halaman usage (`text/markdown`) |

- `resources/list` mengembalikan setiap sumber daya yang tersedia dengan URI,
  nama, tipe MIME, dan ukuran.
- `resources/read` mengembalikan isi teks satu sumber daya menurut URI.
- Resolusi URI dibatasi ke root dokumen publik yang disetujui; traversal,
  lompatan simbolik, dan skema yang tidak didukung (`file://`, `http://`,
  dll.) ditolak.
- Setiap berkas sumber daya dibatasi 1 MiB dan divalidasi UTF-8.


## Kontrak

- Mengikuti perubahan secara langsung: discovery package, executable, dan
  skill membaca pohon dokumen dan layout sumber pada setiap panggilan tool
  (tanpa cache), sehingga update framework — package/halaman/skill baru,
  dihapus, atau diubah — langsung terlihat tanpa restart server. Direktori
  sumber tanpa halaman usage tetap muncul dengan languages kosong sebagai
  penanda belum terdokumentasi.
- Baca-saja: server tidak pernah menulis file, mengeksekusi kode, atau
  membuat permintaan jaringan keluar. Satu-satunya socket yang dibuka adalah
  listener HTTP dalam mode `-http`.
- Root docs wajib berisi `docs/public/usage/en/`; startup gagal dengan cepat
  dan jelas bila tidak. `.agents/skills/` yang hilang cukup menghasilkan
  daftar skill kosong.
- Nama package divalidasi terhadap path traversal; package/bahasa/skill tak
  dikenal dikembalikan sebagai tool error (`isError: true`).
- Notifikasi tidak direspons; method/tool tak dikenal mengikuti konvensi MCP.

## Batasan

- Transport HTTP sengaja minimal: satu JSON request/response per POST, tanpa
  stream SSE yang diinisiasi server, tanpa sesi dan tanpa resumability.
- Satu bearer token statis saja — tanpa identitas per klien atau otorisasi
  yang ramai. Put TLS terminasi dan otorisasi per klien di reverse proxy
  tepercaya untuk deployment bersama; header forwarded tidak dipercaya.
- `SourceExists` pada `list_packages` mencerminkan layout checkout repo penuh;
  pada deployment khusus docs nilainya dapat false meski docs tetap disajikan.


## Lihat juga

- [Paket root](root.md)
- [Paket `workflow`](workflow.md)
- [Indeks panduan usage](README.md)
