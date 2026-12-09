# Paket adapterproto

> Status: `Experimental` · Import: `github.com/adhitiad/gotorch/src/adapterproto` · Bahasa: Indonesia

## Ringkasan

Protokol wire berversi (versi protokol 1), terautentikasi, dan berbatas
untuk worker compute eksternal opsional: handshake yang menukar
advertisement `polyglot`, panggilan operasi hasil negosiasi, payload
tensor terchunk terverifikasi digest, pembatalan, dan shutdown teratur.

## Penggunaan

```bash
go doc github.com/adhitiad/gotorch/src/adapterproto
go test ./src/adapterproto -count=1
```

## Kontrak

- Handshake gagal-tertutup: frame pertama wajib hello dengan versi
  protokol yang didukung dan kredensial yang diterima `Authenticator`
  server. Authenticator nil menolak semua handshake. Callback
  mengembalikan identitas worker terautentikasi; aplikasi mengikatnya
  ke pemeriksaan kredensial gateway/fleet yang ada.
- Setelah autentikasi server mengirim `polyglot.Advertisement`; client
  menegosiasikannya dengan `polyglot.Negotiate` terhadap
  `HostRequirements`-nya. Negosiasi yang tidak kompatibel menggagalkan
  connection.
- Operasi adalah handler Go yang diregistrasikan aplikasi dan wajib
  sama persis dengan advertisement. Protokol tidak pernah menjalankan
  perintah jaringan atau memuat kode.
- Payload berbingkai panjang, terchunk di atas `MaxChunkBytes`,
  terverifikasi digest atas payload hasil rakitan, dan dibatasi
  `Limits` di kedua sisi. Versi 1 hanya mendukung tensor contiguous
  row-major.
- Deadline berjalan di header panggilan dan membatasi konteks handler;
  frame cancel membatalkan handler sebanding yang sedang berjalan.
  Hasil selesai di-cache oleh (operasi, request ID) dengan entri dan
  byte berbatas; pemutaran ulang request ID yang selesai mengembalikan
  hasil cache tanpa menjalankan handler lagi.
- Retry client berbatas (`RetryPolicy`) dan hanya berlaku pada
  kegagalan transport, selalu memakai request ID yang sama. Error
  terstruktur memakai himpunan kode tertutup; teks error handler tidak
  pernah diteruskan.
- Shutdown adalah pertukaran frame eksplisit: handler yang berjalan
  dibatalkan dan ditunggu dalam masa grace sebelum connection ditutup.
- Tenant dan correlation ID berpropagasi dari konteks observability
  pemanggil hanya untuk atribusi; keduanya tidak pernah memberi
  otorisasi. Cache idempotensi terikat identitas terautentikasi plus
  tenant. Payload tensor adalah salinan contiguous little-endian di
  wire; tidak ada semantik zero-copy atau shared-memory.

## Verifikasi

```bash
go test ./src/adapterproto -count=1
```

## Lihat juga

- [Panduan interoperabilitas polyglot](../../guides/POLYGLOT_INTEROPERABILITY.md) · [Paket `polyglot`](polyglot.md) · [Paket `gateway`](gateway.md)
