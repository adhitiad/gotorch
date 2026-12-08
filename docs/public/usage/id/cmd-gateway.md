# Executable `cmd/gateway`

> Status: `Implemented` · Path: `cmd/gateway/main.go`

## Ringkasan

Menyajikan subset HTTP inference API terversi (TASK_17 T17.1) untuk satu model GGUF lokal: memuat model lewat loader `inference` yang sama dengan `cmd/gguf`, membungkusnya dengan `gateway.GGUFBackend`, dan menyajikan `/v1/chat/completions` (termasuk streaming SSE), `/v1/models`, health, readiness, dan diagnostics terbatas. Semuanya GoTorch murni; tidak ada Python, layanan terhost, atau dependensi jaringan selain listener HTTP itu sendiri. Routing worker remote dan terminasi TLS bukan bagian executable ini.

## Pemakaian

```bash
go run ./cmd/gateway -path=model.gguf -addr=127.0.0.1:8080
curl -s localhost:8080/v1/models
curl -s localhost:8080/v1/chat/completions -H 'Content-Type: application/json' \
  -d '{"messages":[{"role":"user","content":"hi"}],"max_tokens":16}'
curl -sN localhost:8080/v1/chat/completions -H 'Content-Type: application/json' \
  -d '{"messages":[{"role":"user","content":"hi"}],"stream":true}'
```

| Flag | Default | Tujuan |
| --- | --- | --- |
| `-addr` | `127.0.0.1:8080` | Alamat listen (loopback secara default) |
| `-path` | wajib | Berkas model GGUF |
| `-model` | nama dasar berkas | ID model terdaftar |
| `-max-new` | `128` | Cap token baru generator saat konstruksi |
| `-max-prompt-tokens` | `512` | Cap token prompt generator |
| `-auth-token-env` | `GOTORCH_GATEWAY_TOKEN` | Variabel environment pemegang token bearer opsional |
| `-worker` | false | Menyajikan protokol worker HTTP (`/worker/chat`, stream, embed) alih-alih inference API |
| `-tls-cert` / `-tls-key` | kosong | Berkas sertifikat/kunci server TLS (keduanya wajib bersama) |
| `-client-ca` | kosong | Berkas CA yang mewajibkan sertifikat klien terverifikasi (mTLS) |
| `-allow-plaintext` | false | Secara eksplisit mengizinkan HTTP plaintext di alamat non-loopback |

## Kontrak

- Error flag keluar dengan kode `2`; kegagalan load model dan serve keluar `1`; shutdown graceful (SIGINT/SIGTERM) keluar `0`.
- Model wajib membawa tokenizer yang terikat di metadata GGUF-nya; tidak ada fallback tokenizer demo di jalur serving ini.
- Token bearer dibaca dari environment, tidak pernah dari argv, dan tidak pernah dicetak. Tanpanya, endpoint selain `/healthz` terbuka bagi proses lokal di mesin yang sama (default loopback).
- Isi prompt/output tidak dicatat; baris startup hanya mencetak alamat, ID model, dan status auth.

## Batasan

- Hanya satu model GGUF terembed; endpoint embeddings melaporkan model tidak mampu sampai backend embedding didaftarkan aplikasi yang mengembed lewat paket `gateway`.
- `max_tokens` per request dibatasi cap gateway, sedangkan cap generation efektif tetap oleh `-max-new` saat konstruksi.
- Tidak ada listener TLS, registrasi worker, atau routing multi-model di executable ini (subtask TASK_17 berikutnya yang menanganinya).

## Lihat juga

- [Paket `gateway`](gateway.md)
- [Paket `inference`](inference.md)
- [Executable `cmd-gguf`](cmd-gguf.md)
