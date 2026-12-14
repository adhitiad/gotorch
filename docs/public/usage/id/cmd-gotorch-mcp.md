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
- Permukaan dokumentasi memakai satu bearer token statis. Alat runtime
  (di bawah) juga memerlukan principal per pemanggil terverifikasi
  beserta role; token transport saja tidak memberikan akses runtime. Taruh
  terminasi TLS di reverse proxy tepercaya untuk deployment bersama; header
  forwarded hanya dipercaya bila dikonfigurasi eksplisit untuk identitas
  runtime (lihat Alat runtime).
- `SourceExists` pada `list_packages` mencerminkan layout checkout repo penuh;
  pada deployment khusus docs nilainya dapat false meski docs tetap disajikan.


## Alat runtime (opsional, nonaktif secara default)

Executable yang sama secara opsional dapat menyajikan permukaan runtime
terbatas. Permukaan ini **nonaktif secara default**: tanpa `-runtime-config`
server hanya melayani dokumentasi persis seperti di atas. Tidak ada alat
shell, subprocess, eksekusi kode, tulis filesystem, egress jaringan, unduh
model, training, tulis checkpoint, deployment, atau kontrol worker.

| Alat | Tujuan |
| --- | --- |
| `runtime_status` | Ringkasan terbatasi ready/degraded/unavailable dan hitungan model/backend (tidak pernah ketersediaan inferensi) |
| `list_approved_models` | Alias allowlist operator dengan revisi immutable, urutan stabil, tanpa path |
| `inspect_approved_model` | Satu alias allowlist: arsitektur, dtype, format, kuantisasi, tokenizer, revisi, tingkat bukti, alasan fallback |
| `list_available_backends` | Adapter artefak terdaftar dengan status/bukti adapter; registrasi saja tidak pernah dilaporkan sebagai dukungan yang dapat dieksekusi |
| `run_bounded_inference` | Satu generation sinkron terbatasi terhadap model allowlist yang sudah dimuat; hanya diiklankan bila model benar-benar dimuat |

Tidak ada alat hasil asinkron: panggilan bersifat sinkron dan terbatasi,
dan alias yang ditolak/tak dikenal mengembalikan satu penolakan generik
yang tidak mengungkap keberadaan alias terlindungi.

### Pengaktifan dan provisioning

```bash
go run ./cmd/gotorch-mcp -http 127.0.0.1:8080 \
  -runtime-config /path/to/runtime-tools.json \
  -runtime-registry /path/to/models.json
```

Konfigurasi yang tidak valid atau tidak lengkap membuat startup gagal
secara tertutup (fail closed). Contoh konfigurasi (durasi menerima string
seperti `"30s"`; tidak ada rahasia di berkas ini):

```json
{
  "enabled": true,
  "model_aliases": [
    { "alias": "qwen-05b", "model_name": "qwen2.5-0.5b-instruct", "revision": "9217f5db79a29953eb74d5343926648285ec7e67" }
  ],
  "tool_policies": [
    { "name": "runtime_status", "enabled": true, "authorized_roles": ["operator"] },
    { "name": "list_approved_models", "enabled": true, "authorized_roles": ["operator"] },
    { "name": "inspect_approved_model", "enabled": true, "authorized_roles": ["operator"] },
    { "name": "list_available_backends", "enabled": true, "authorized_roles": ["operator"] },
    { "name": "run_bounded_inference", "enabled": true, "authorized_roles": ["operator"],
      "max_input_bytes": 65536, "max_output_tokens": 512, "max_context_tokens": 4096 }
  ],
  "caller_identity": {
    "require_authenticated": true,
    "principals": [
      { "id": "op-1", "roles": ["operator"], "token_env": "GOTORCH_MCP_OP_TOKEN" }
    ]
  },
  "timeouts": { "mcp_request_timeout": "30s", "inference_timeout": "30s" },
  "concurrency": { "max_in_flight": 4, "max_queue_depth": 8 },
  "quotas": { "max_calls_per_caller_per_minute": 60, "max_concurrent_calls_per_caller": 2, "max_total_concurrent_calls": 4 },
  "retention": { "ttl": "10m", "max_retained_results": 1000 }
}
```

Pemilihan model selalu memakai alias opaque tersebut yang memetakan ke
revisi immutable di registry — tidak pernah path atau URL dari pemanggil.
Registry model (`models.json`, schema version 2) mencatat nama,
versi, direktori relatif, artefak dengan digest SHA-256, revisi, dan
metadata deskriptif milik operator. Saat startup server hanya memuat
artefak GGUF yang berada di dalam direktori registry (bobot strict;
tokenizer yang terikat dari metadata GGUF wajib ada). Model yang gagal
dimuat dilaporkan degraded dan tidak pernah diiklankan dapat dieksekusi;
format lain tetap hanya inspeksi.

### Budget, otorisasi, dan audit

- Setiap panggilan runtime memerlukan principal terverifikasi terautentikasi
  dengan role yang diizinkan policy alatnya (default deny). Token bearer
  principal dibaca sekali saat startup dari variabel lingkungan
  terkonfigurasi (`token_env`), dibandingkan secara constant-time, dan
  merupakan snapshot startup: rotasi memerlukan restart terkontrol. Header
  `trusted_header` terkonfigurasi hanya dihormati di balik reverse proxy
  tepercaya yang menyetelnya. Pada stdio tidak ada principal kecuali
  operator secara eksplisit menyetel `GOTORCH_MCP_STDIO_CALLER` ke ID
  principal terkonfigurasi untuk proses anak yang diluncurkannya.
- Sebelum dan selama inferensi server menegakkan batas byte prompt,
  `max_output_tokens`, batas konteks model, timeout inferensi/MCP, batas
  in-flight dan antrean, reservasi workspace per run yang diturunkan dari
  deskriptor model, dan kuota admission per pemanggil/total. Panggilan
  yang antre penuh atau di luar budget gagal secara generik
  (`model runtime busy`, `inference timed out`, `inference cancelled`)
  tanpa detail backend.
- Generation bersifat greedy deterministik; pemanggil tidak dapat memilih
  parameter sampling, backend, loader, atau kode. Hasil membawa alias,
  revisi, kapabilitas backend yang benar-benar terikat, output terbatasi,
  `output_trust: untrusted_model_output`, hitungan token, durasi, dan
  alasan selesai. Output model adalah data tak tepercaya: jangan pernah
  mengeksekusinya atau memperlakukannya sebagai instruksi ke server.
- Satu record audit teredaksi per panggilan runtime (allow/deny, alias
  allowlist, ID principal, kategori alasan, korelasi model/revisi, durasi,
  hitungan token) ditulis sebagai baris JSON ke stderr melalui kontrak log
  TASK_21. Prompt, completion, token, header, dan path filesystem tidak
  pernah diaudit.

### Contoh klien generik

Dukungan klien bervariasi menurut revisi MCP dan transport; mulailah dari
`tools/list`. Bentuk HTTP generik (token dari environment shell Anda,
tidak pernah di-commit):

```bash
curl -s http://127.0.0.1:8080/mcp \
  -H 'Content-Type: application/json' \
  -H 'Accept: application/json' \
  -H 'MCP-Protocol-Version: 2026-07-28' \
  -H 'Mcp-Method: tools/call' \
  -H 'Mcp-Name: runtime_status' \
  -H "Authorization: Bearer $GOTORCH_MCP_OP_TOKEN" \
  -d '{"jsonrpc":"2.0","id":"1","method":"tools/call","params":{"_meta":{"io.modelcontextprotocol/protocolVersion":"2026-07-28","io.modelcontextprotocol/clientCapabilities":{}},"name":"runtime_status","arguments":{}}}'
```

### Shutdown insiden

`SIGINT`/`SIGTERM` menguras request transport yang berjalan, kemudian
model termuat ditutup. Penahanan tercepat adalah restart tanpa
`-runtime-config` (alat runtime hilang) atau menghapus/mencabut alias dan
principal di konfigurasi operator lalu restart; konfigurasi dan token
adalah snapshot startup, jadi edit tidak pernah berlaku live.

### Batasan

- Hanya panggilan sinkron; tanpa job background, pengambilan hasil,
  streaming token, API batch, atau sampling/backend pilihan pemanggil.
- Hanya model GGUF yang di-provision operator dan dimuat strict saat
  startup yang dapat menjalankan inferensi; sisanya gagal eksplisit
  sebagai unavailable/degraded, bukan fallback diam-diam.
- Reservasi workspace per run adalah estimasi turunan deskriptor yang
  ditegakkan jalur admission runtime, bukan pengukuran memori eksak.
- Paritas checkpoint nyata untuk permukaan ini adalah kualifikasi
  env-gated (`GOTORCH_MCP_TEST_GGUF`); CI biasa tanpa fixture terpin
  melewatkannya, dan bukti eksekusi native Linux berasal dari matriks CI
  saat push.

## Lihat juga

- [Paket root](root.md)
- [Paket `workflow`](workflow.md)
- [Indeks panduan usage](README.md)
