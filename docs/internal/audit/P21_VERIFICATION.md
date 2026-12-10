# P21 Verification — Multi-Process and Cross-OS Gateway Evidence

Tanggal: 2026-12-09. Scope: P21-008 (dan gerbang T17.7 di TASK_17).
Dokumen ini catatan bukti; status tugas tetap di `TASK.md` /
`TASK_17.md`. Tidak ada perubahan kode pada sesi ini — temuan
jaringan WSL di bawah adalah perilaku lingkungan, bukan bug gateway.

## 1. Topologi yang benar-benar dijalankan sesi ini

| Topologi | Arah harness | Hasil |
| --- | --- | --- |
| Local-only in-process | Suite `src/gateway` (berjalan rutin) | Terverifikasi sebelumnya dan tetap hijau pada suite penuh sesi ini |
| Multi-process loopback satu OS (Windows) | `TestMultiprocessGatewayAndWorker`, `TestMultiprocessMTLSWorkerProcess` (test binary di-re-exec sebagai proses worker) | **PASS** sesi ini |
| Cross-OS: router di guest WSL2 → worker proses Windows | `TestMultihostWorkerOptIn` (binary linux di guest, `GOTORCH_GATEWAY_WORKER_URL=http://127.0.0.1:18742`) ke proses anak Windows | **PASS** (chat, stream, embeddings) |
| Node loss cross-OS | Worker Windows dimatikan di tengah seri | Harness guest gagal `connection refused` sebagaimana diharapkan; worker dinyalakan ulang → **PASS** lagi (recovery) |
| Router Windows → worker guest di IP guest (NAT) | Harness opt-in dari Windows ke `http://10.10.2.93:18741` | Timeout/refused — kegagalan jaringan WSL NAT sesi ini, bukan gateway (worker terbukti sehat dari dalam guest, lihat §2) |
| Dua mesin fisik terpisah | — | **Tidak dijalankan**: hanya satu mesin fisik tersedia |

Detail run cross-OS: worker Windows adalah proses anak test binary
gateway (`GOTORCH_GATEWAY_MP_WORKER=1`, listen `127.0.0.1:18742`),
router+executor adalah test binary linux yang sama yang
dikompilasi silang (`GOOS=linux go test -c ./src/gateway`) dan
dijalankan di guest Ubuntu WSL2 (`x86_64`, Go guest tidak diperlukan
karena biner statis). Platform descriptor yang diiklankan ke direktori
adalah `windows/amd64`; verifikasi direktori lolos, dan ketiga
operasi harness (chat, stream dengan delta, satu vektor embedding
per input) lulus end-to-end melintasi batas OS.

## 2. Upaya arah sebaliknya dan temuan jaringan WSL (dicatat apa adanya)

Sebelum arah yang berhasil, dua upaya dijalankan dan gagal pada
lapisan jaringan guest, bukan pada gateway:

1. Worker guest terikat `0.0.0.0:18741` ternyata listen sebagai
   `[::]:18741` dan menolak koneksi IPv4 bahkan dari dalam guest
   sendiri (probe python3 guest: `Connection refused` ke
   `127.0.0.1`). Terikat eksplisit ke IP guest `10.10.2.93:18741`
   memperbaiki penerimaan di dalam guest (probe yang sama
   mengembalikan jawaban worker yang benar), tetapi koneksi dari
   Windows host ke IP guest tetap timeout pada sesi ini
   (networkingMode NAT gagal dikonfigurasi dan fallback ke
   VirtioProxy pada log WSL sesi ini).
2. Guest ke IP gateway NAT `10.10.0.1` juga refused — alamat itu
   bukan alamat host (bind eksplisit ke sana ditolak sistem operasi).

Konfigurasi yang akhirnya bekerja adalah loopback termirror WSL:
router guest dan worker host berbagi namespace jaringan loopback
yang sama. Itu sebabnya klasifikasi di §3 sengaja tidak menaikkan
bukti ini menjadi multi-host fisik.

## 3. Klasifikasi batas terverifikasi (untuk P21-008)

- **Terbukti**: serving lokal, routing multi-proses dalam satu OS
  (termasuk mTLS antar-proses dan node-loss/restart setara-objek),
  dan routing lintas OS antara proses Windows dan proses guest
  WSL2 (kernel, sistem berkas, dan ruang proses terpisah; jaringan
  loopback termirror yang sama).
- **Belum terbukti**: dua mesin fisik terpisah — jaringan fisik
  antar-mesin, latensi/partisi WAN-LAN, dan perilaku pada host kedua
  yang tidak berbagi apa pun dengan host pertama. Tidak ada mesin
  kedua pada lingkungan sesi ini, dan WSL2 guest berbagi mesin fisik
  yang sama dengan host, jadi bukti §1 tidak dapat dinyatakan
  sebagai bukti tersebut.

Karena itu P21-008 dan item eksekusi T17.7 **tetap belum dicentang**
dengan alasan yang diperbarui, sementara batas terpublikasi di
halaman usage `gateway` (keempat bahasa) kini menyatakan bukti
cross-OS di atas beserta batasannya secara eksplisit. Item yang
tersisa untuk menuntaskan keduanya persis satu: menjalankan
harness opt-in yang sama (`TestMultihostWorkerOptIn` +
`.github/scripts/gateway-multihost-verify.*`, idealnya dengan
TLS/mTLS) melawan worker pada mesin fisik kedua dan mencatat
host/OS/Go versions, per-operasi hasilnya.

## 4. Bukti perintah (2026-12-09, Windows AMD64 + guest WSL2 Ubuntu)

```powershell
go test ./src/gateway/ -run "Multiprocess|MultiProcess" -count=1 -v
# TestMultiprocessGatewayAndWorker PASS, TestMultiprocessMTLSWorkerProcess PASS

$env:GOOS='linux'; $env:GOARCH='amd64'; $env:CGO_ENABLED='0'
go test -c -o gateway.test ./src/gateway   # biner linux untuk guest
# guest: GOTORCH_GATEWAY_MP_WORKER=1 ... /tmp/gateway.test (worker Windows di host)
# guest: GOTORCH_GATEWAY_WORKER_URL=http://127.0.0.1:18742 \
#        GOTORCH_GATEWAY_WORKER_PLATFORM=windows/amd64 \
#        /tmp/gateway.test -test.run TestMultihostWorkerOptIn
# PASS (chat+stream+embed); worker host dimatikan -> FAIL refused; dinyalakan ulang -> PASS
```

Semua proses worker uji sesi ini sudah dimatikan; tidak ada listener
yang tertinggal.
