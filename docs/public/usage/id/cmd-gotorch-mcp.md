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

Klien remote mengirim `Authorization: Bearer <token>` bila token diatur.

## Tool

| Tool | Kegunaan |
| --- | --- |
| `list_packages` | Semua package/executable terdokumentasi: nama, import path, bahasa, path dokumen, status, keberadaan sumber |
| `get_package_docs` | Markdown dokumentasi lengkap satu halaman (`name`, `language` opsional: en/id/jp/zh) |
| `search_docs` | Pencarian substring case-insensitive (`query`, `language`/`limit` opsional) dengan nomor baris dan snippet |
| `list_skills` | Skill repo beserta nama, deskripsi, dan path |
| `get_skill` | Isi lengkap `SKILL.md` berdasarkan nama direktori skill |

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
  stream SSE yang diinisiasi server atau resumability sesi.
- Satu bearer token statis saja — tanpa identitas per klien. Pakai TLS dan
  auth per klien di reverse proxy untuk deployment bersama.
- `SourceExists` pada `list_packages` mencerminkan layout checkout repo
  penuh; pada deployment khusus docs nilainya dapat false meski docs tetap
  disajikan.

## Lihat juga

- [Paket root](root.md)
- [Paket `workflow`](workflow.md)
- [Indeks panduan usage](README.md)
