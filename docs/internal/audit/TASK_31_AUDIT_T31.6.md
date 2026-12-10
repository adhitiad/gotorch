# Audit T31.6 — Evidence Readiness: Pencatatan Ukuran Terstruktur, Protokol Trial Berulang, Review Ancaman

Tanggal: 2026-12-10. Scope: T31.6 di `docs/internal/planning/TASK_31.md`,
mengikuti audit T31.1–T31.5. Ukuran pada subtask ini adalah
**loopback/rehearsal satu host** dan dinyatakan begitu di setiap
tempat; tidak ada pengukuran jaringan antar-host dan tidak ada
butir T31.6 yang dicentang.

## 1. Yang ditambahkan sesi ini (test-only, tanpa perubahan produksi)

| Harness | Baris ukuran baru |
|---|---|
| `src/distributed/multimachine_test.go` | `MM_MEASURE op=<op> step=<n> call_us=<n> bytes=<payload-lokal>` per operasi berhasil (Broadcast/AllReduce/AllGather/ReduceScatter/Reduce/Barrier) dan `MM_RESOURCE platform=<os/arch> go=<ver> wall_ms=<…> heap_alloc_bytes=<…> goroutines=<…>` di akhir run. `call_us` adalah durasi panggilan lokal rank ini; karena semua rank menjalankan urutan yang sama, peer dapat mengirim lebih dulu sehingga nilai sesudah operasi pertama dapat mendekati nol — angka ini **bukan** latensi jaringan (dinyatakan juga di komentar kode). Makna jaringan pada run tersebut adalah wall total dan durasi operasi pertama yang mencakup dial/handshake serta menunggu peer siap |
| `src/gateway/multiprocess_test.go` | `GW_MEASURE op=chat duration_ms=… worker=… attempts=… text_bytes=…`, `op=stream … deltas=… stream_bytes=…`, `op=embeddings … vectors=…`. Prompt fixture harness adalah `"ping"`; baris ini tidak memuat prompt/output/token |
| `src/fleet/qualification_test.go` | `FLEET_MEASURE op=healthz\|workers\|diagnostics duration_ms=… status=… [body_bytes=…]` pada harness dua-host |

## 2. Angka loopback sesi ini (bukan evidence jaringan)

Host: `humas`, Windows AMD64, Go 1.27.4, commit `bc1edcd` plus
perubahan harness sesi-sesi TASK_31 yang belum ter-commit. Semua
angka di bawah dari satu mesin fisik; jangan dikutip sebagai
performa multi-host.

- **Scaling collective multi-proses** (`GOTORCH_DISTRIBUTED_SCALING=1`,
  workload terkalibrasi di dalam test, median dari pengukuran test):
  world=1 elapsed 800,94ms sync 0s efficiency 1,0000; world=2
  elapsed 402,35ms sync 2,0114ms efficiency 0,9953; world=4 elapsed
  204,97ms sync 3,6746ms efficiency 0,9769. Ini overhead sinkronisasi
  loopback terhadap workload test, seperti catatan test aslinya.
- **Rehearsal collective mTLS dua-proses** (steps=3, vector=24,
  payload lokal 192 byte/rank): wall rank 0 `117,4ms`, rank 1
  `115,4ms`; heap teralokasi akhir ±712–717KB, goroutine 4.
  Broadcast pertama ±112,8ms mencakup proses peer yang belum siap
  saat rank ini mulai (skrip operator memulai kedua proses
  berurutan) — bukan handshake murni.
- **Rehearsal gateway**: chat 3,123ms (text 12 byte), embeddings
  0,531ms; stream 2000,8ms adalah **jeda buatan 2 detik** mode
  slow anak test untuk rehearsal cancel, bukan latensi gateway.
- **Rehearsal fleet**: healthz 3,103ms (request pertama),
  workers 0,523ms, diagnostics 0,518ms (body 142 byte).

## 3. Protokol trial untuk run independent-host (definisi T31.6)

Berlaku untuk ketiga alur (gateway, collective/DDP, fleet) pada
topologi T31.0 §6. Protokol ini adalah definisi workstream untuk
run kualifikasi TASK_31, bukan standar eksternal.

1. **Baseline sebelum trial**: `multihost-env-check` lulus di kedua
   host (termasuk pindai expiry), `ping` LAN antar-host 20 sampel
   dicatat (min/avg/max), offset jam kedua host dicatat.
2. **Jumlah trial**: minimum 3 trial sukses per alur dengan config
   dan commit identik (5 bila jendela waktu tersedia). Trial gagal
   dan trial yang sengaja digagalkan (kill/partition) **dicatat
   dalam tabel yang sama** — tidak ada pembuangan outlier tanpa
   alasan tertulis, dan tidak ada rata-rata tanpa distribusi:
   laporkan semua nilai trial plus median, min, max per ukuran.
3. **Ukuran per alur**:
   - Collective/DDP: baris `MM_MEASURE` per operasi dari kedua
     rank + `MM_RESOURCE` (wall, heap, goroutine) + hasil akhir
     DDP (weight/bias). Latensi jaringan dirujuk dari baseline
     ping dan wall operasi pertama; `call_us` tidak boleh dikutip
     sebagai RTT (§1).
   - Gateway: baris `GW_MEASURE` chat/stream/embeddings + waktu
     wall yang dicatat operator antara kill worker dan PASS
     berikutnya pada langkah recovery (recovery time), dari
     timestamp log operator — harness tidak mencetak jam dinding.
   - Fleet: baris `FLEET_MEASURE` dari harness smoke + durasi
     langkah `fleetctl` per operasi (status dan generation sudah
     dicatat runbook T31.5) dan waktu pulih sesudah kill/restart
     controller dari timestamp operator.
   - Resource usage OS (CPU/RSS per host) dicatat operator dari
     fasilitas OS (`/usr/bin/time -v` di Linux, Task Manager/
     `Get-Process` di Windows) untuk jendela run yang sama;
     harness Go hanya menyediakan heap/goroutine prosesnya sendiri.
4. **Matriks yang diisi**: satu baris per pasangan
   (OS host A × OS host B × jaringan) yang benar-benar dijalankan,
   dengan ukuran per alur. Baris yang terisi hari ini hanya
   rehearsal loopback dan lintas-OS WSL2 fungsional (tanpa
   ukuran) — keduanya **bukan** baris kualifikasi. Tidak ada
   generalisasi ke OS, NIC, atau topologi lain dari baris yang
   terisi.
5. **Artefak**: direktori run di luar repo per host
   (`<run-id>/host-a/`, `<run-id>/host-b/`) berisi stdout/stderr
   mentah kedua proses, output env-check, dan config JSON
   teredaksi. Hanya ringkasan teredaksi (tabel trial, bukan log
   mentah) yang masuk ke repository pada audit penutupan T31.7.
   Redaksi wajib: nilai token/secret, isi kunci privat, prompt
   nyata (harness memakai fixture `"ping"`), dan alamat yang
   bukan bagian topologi yang dinyatakan.

## 4. Review ancaman untuk run kualifikasi (terkonsolidasi)

| Area | Asumsi/eksposur | Mitigasi yang sudah ada / wajib pada run |
|---|---|---|
| Identity peer transport | Yang terbukti adalah kepemilikan sertifikat dari CA kualifikasi, bukan pengikatan sertifikat→`WorkerID` per koneksi (temuan F-T31.2-1 di audit T31.2) | CA privat khusus run, sertifikat per host, buku alamat peer tetap dari config; nyatakan model trust ini di evidence record |
| Pencabutan sertifikat | Tidak ada CRL/OCSP pada `TLSConfig` | Sertifikat umur-pendek + ganti trust bundle & restart (teruji loopback T31.2); revokasi kredensial aplikasi segera di gateway/fleet |
| Waktu | Validitas sertifikat bergantung jam host; discovery T31.1 menemukan Windows Time mati di Host A | NTP aktif kedua host adalah syarat env-check; offset dicatat per trial |
| Eksposur jaringan | Port tetap 18741 (gateway worker), 29500–29501 (distributed), 8443 (fleet controller TLS) | Firewall hanya antar-kedua-host;fleet handler wajib di belakang TLS oleh aplikasi (plaintext controller mengekspos kredensial); `cmd/gateway` menolak plaintext non-loopback tanpa flag eksplisit; mode aman transport menolak plaintext/noop-auth |
| Secret & log | Token hanya lewat env/berkas di luar repo; skrip env-check menolak path sertifikat/config di dalam repo dan tidak mencetak nilai | Direktori run di luar repo (§3.5); baris `*_MEASURE` hasil sesi ini tidak memuat token/prompt/isi; log handshake TLS hanya alamat remote |
| Input tak tepercaya | Pesan peer, body HTTP, dan metadata worker diperlakukan tak tepercaya | Batas `ResourceLimits`/ukuran pesan, validasi dtype/shape antar-rank, body fleet ≤1MiB dengan field tak dikenal ditolak, limit body/token gateway (phase sebelumnya) |
| LAN bersama | Discovery menemukan LAN bersama padat yang tidak terkendali | Run kualifikasi memakai LAN/VLAN privat terkendali kedua host; bila Wi-Fi terpaksa dipakai, throughput tidak boleh digeneralisasi dan dicatat sebagai batas |
| Penyalahgunaan harness | Env opt-in (`allow_loopback`, `allow_insecure`, `ALLOW_LOOPBACK=1`) dapat menyamarkan rehearsal sebagai run kualifikasi bila tidak dicatat | Guard mencetak PERINGATAN pada jalur rehearsal; evidence record wajib menyatakan mode setiap run; review penutupan T31.7 memeriksa tidak ada rehearsal yang dikutip sebagai kualifikasi |

## 5. Status per butir T31.6

| Butir | Kesiapan sesi ini | Menunggu |
|---|---|---|
| Ukur latency/throughput/collective duration/recovery time/resource | Instrumen `*_MEASURE`/`MM_RESOURCE` di ketiga harness + angka loopback §2 | Trial antar-host per protokol §3 |
| Trial berulang termasuk kegagalan | Protokol §3.2 didefinisikan (minimum, pelaporan gagal, tanpa cherry-picking) | Eksekusi trialnya pada dua host |
| OS/network matrix tanpa generalisasi | Matriks dan aturan baca didefinisikan §3.4; baris kualifikasi masih kosong | Pengisian baris dari run nyata |
| Review threat/firewall/cert/operasional | Review terkonsolidasi §4 + mitigasi dari T31.1/T31.2 | Pemeriksaan terhadap konfigurasi host nyata saat provisioning |
| Log/artefak teredaksi | Layout dan aturan redaksi §3.5; harness terbukti tidak mencetak secret pada rehearsal | Artefak run nyata di direktori luar repo |

Tidak ada butir yang dicentang: kelimanya menuntut eksekusi dan
inspeksi pada environment dua-host.

## 6. Verifikasi sesi ini

```text
GOTORCH_DISTRIBUTED_SCALING=1 go test ./src/distributed/ -run TestMeasureMultiProcessScaling -count=1 -v
# PASS dengan angka §2 (world 1/2/4).

# Rehearsal collectives dua-proses mTLS loopback: PASS kedua rank,
# baris MM_MEASURE/MM_RESOURCE terbit (§2 untuk nilai wall).
# Rehearsal gateway loopback: PASS, GW_MEASURE chat/stream/embed
# terbit (stream memuat jeda buatan 2s mode slow).
# Rehearsal fleet melawan anak controller: PASS, FLEET_MEASURE
# healthz/workers/diagnostics terbit.
# go vet tiga paket bersih; suite penuh gateway dan fleet PASS
# (perubahan hanya pada log test harness).
```

Tidak dijalankan: `go test ./...` penuh (perubahan hanya pada
log test harness), `-race` (CI Linux), benchmark `-bench` baru
(subset pengukuran yang ada sudah dijalankan lewat scaling test
dan rehearsal di atas), dan seluruh pengukuran antar-host.

## 7. Batas klaim

Instrumen dan protokol T31.6 siap; angkanya belum ada untuk
jaringan antar-host. Tidak ada klaim latensi, throughput,
kapasitas, atau perilaku OS/jaringan di luar matriks loopback
dan WSL2 fungsional yang sudah tercatat.
