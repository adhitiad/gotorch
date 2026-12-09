# Executable `cmd/fleetctl`

> Status: `Implemented` · Jalur: `cmd/fleetctl/main.go`

## Ringkasan

CLI operator untuk control plane fleet. Ia hanya berbicara ke HTTP API fleet terautentikasi (`/fleet/v1`) dan menawarkan operasi typed — inspect, configure desired state, enroll, deploy, rollback, drain, release, retire, dan requalify — tanpa akses remote-shell ke host worker. Tidak ada keharusan platform hosted: sisi server adalah proses Go yang sama yang melayani model secara lokal.

## Penggunaan

```bash
export GOTORCH_FLEET_TOKEN='<credential-operator-terscoped>'
go run ./cmd/fleetctl -server https://controller.example:8443 health
go run ./cmd/fleetctl -server https://controller.example:8443 workers cluster-a
go run ./cmd/fleetctl -server https://controller.example:8443 desired-get cluster-a
go run ./cmd/fleetctl -server https://controller.example:8443 desired-put cluster-a desired.json
go run ./cmd/fleetctl -server https://controller.example:8443 enroll enroll.json
go run ./cmd/fleetctl -server https://controller.example:8443 deploy cluster-a inference deploy.json
go run ./cmd/fleetctl -server https://controller.example:8443 drain cluster-a inference worker-1 2 0
go run ./cmd/fleetctl -server https://controller.example:8443 drain-progress cluster-a inference worker-1 0 0
go run ./cmd/fleetctl -server https://controller.example:8443 retire cluster-a inference worker-1
```

| Flag | Default | Tujuan |
| --- | --- | --- |
| `-server` | wajib | Base URL control plane (`http://` loopback atau `https://`) |
| `-token-env` | `GOTORCH_FLEET_TOKEN` | Variabel lingkungan tempat token bearer disimpan |
| `-timeout` | `30s` | Timeout request per run |
| `-allow-plaintext` | `false` | Secara eksplisit mengizinkan HTTP plaintext ke server non-loopback |

## Kontrak

- Token bearer dibaca dari environment yang dinamai `-token-env`, tidak pernah dari argv. Setiap perintah mensyaratkan action operator terscoped yang cocok pada credential itu; token hilang atau hasil rotasi gagal sebelum panggilan pengubah state apa pun dipercaya.
- HTTP plaintext ke server non-loopback ditolak kecuali `-allow-plaintext` diberikan eksplisit. Respons enroll memuat secret worker sekali pakai; perlakukan stdout perintah `enroll` sebagaimana mestinya dan jaga file request enroll (yang memuat secret bootstrap) dengan izin terbatas.
- File input (`desired.json`, `deploy.json`, `enroll.json`) dibatasi ukurannya oleh CLI dan divalidasi ulang oleh server dengan field JSON tak dikenal ditolak. Jalur file adalah argumen posisional sesudah nama perintah.
- Kode keluar: `0` sukses, `1` kegagalan server atau transport (badan error server dicetak ke stderr), `2` error penggunaan/konfigurasi.

## Keterbatasan

- CLI adalah klien operator tipis: ia tidak menjalankan server control plane, tidak meng-enroll worker dengan sendirinya selain panggilan API `enroll`, tidak memantau state terus-menerus, dan tidak mengeksekusi apa pun pada host worker. Penyajian dan terminasi TLS disediakan aplikasi yang memasang handler fleet.

## Lihat juga

- [Paket `fleet`](fleet.md) · [Executable `gateway`](cmd-gateway.md)
