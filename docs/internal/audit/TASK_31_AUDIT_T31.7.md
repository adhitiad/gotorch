# Audit T31.7 — Closure Inventory: Gate yang Belum Bisa Ditutup, Sinkronisasi Dokumen, dan Checklist Flip per Gate

Tanggal: 2026-12-10. Scope: T31.7 di `docs/internal/planning/TASK_31.md`.

**Hasil utama yang jujur: tidak ada gate yang ditutup pada subtask
ini.** `P21-008`, `P22-005`, dan `P27-008` masing-masing menuntut
evidence pada mesin fisik terpisah, dan evidence itu belum ada
(T31.1 provisioning masih blocker eksternal). Menutup salah satunya
dari rehearsal loopback/WSL2 sesi T31.0–T31.6 akan melanggar
guardrail TASK_31 §4 dan TASK_25 §2. Yang selesai sesi ini adalah
(a) inventaris syarat persis per gate terhadap evidence yang ada,
(b) sinkronisasi konsistensi dokumen yang memang sudah basi, dan
(c) daftar edit flip yang harus dilakukan kelak per gate agar
penutupan nanti mekanis dan tidak improvisasi.

## 1. Matriks syarat per gate vs evidence saat ini

### P21-008 — separate-host gateway + remote-worker security (TASK_17/T17.7)

Syarat tutup (dari TASK_17 T17.7 acceptance dan DoD butir 4):
harness opt-in multi-mesin lulus pada **dua host terpisah** dengan
mTLS dan fixture model yang dapat direproduksi, tercatat
per-operasi (chat, stream, embeddings, node-loss di host remote)
dengan versi host/OS/Go; autentikasi dan keamanan transport
remote-worker terverifikasi pada deployment tersebut.

Evidence saat ini: local-only, multi-proses loopback termasuk mTLS
antar-proses, dan lintas-OS Windows↔guest WSL2 (chat/stream/embed +
node-loss/recovery, `P21_VERIFICATION.md` 2026-12-09) — semuanya
satu mesin fisik. Kesiapan loopback keamanan/gateway T31.2/T31.3
tercatat di audit masing-masing. **Belum terpenuhi: run dua host
dengan mTLS penuh.**

### P22-005 — separate-host runtime integration (TASK_18/T18.3)

Syarat tutup: perilaku gateway lokal, multi-proses, **dan**
separate-host beserta failure recovery diverifikasi
**independen** — fault-injection (worker loss, partition/timeout,
slow stream, corrupted metadata, queue saturation) yang dalam
evidence saat ini masih lokal/in-process, harus mempunyai
padanan pembuktiannya pada topologi separate-host atas namanya
sendiri, bukan mewarisi run P21-008 secara otomatis.

Evidence saat ini: fault-injection lokal terverifikasi
(`TestT18Gateway*`), loopback multi-proses, dan bukti lintas-OS
WSL2 yang sama dengan P21-008. **Belum terpenuhi: run integrasi
separate-host + fault recovery-nya sendiri.**

### P27-008 — separate-host fleet lifecycle (TASK_23/T23.7)

Syarat tutup: enroll, rollout, drain, partition, restart, dan
recovery lintas host terpisah teruji dengan evidence yang dapat
direproduksi, dan matriks topologi/kegagalan/recovery terbit
(matriks sudah terbit di `FLEET_QUALIFICATION.md` dengan baris
multi-host berstatus unverified).

Evidence saat ini: suite in-process penuh, alur separate-process
loopback, dan lintas-OS WSL2 lifecycle penuh + node-loss/recovery
controller (`P27_VERIFICATION.md` 2026-12-09). Kesiapan T31.5
(duplicate enroll lintas-proses, negatif harness dua-host) tercatat
di audit T31.5. **Belum terpenuhi: lifecycle pada dua mesin fisik.**

## 2. Sinkronisasi yang dilakukan sesi ini

Perubahan konsistensi yang tidak mengubah status gate mana pun:

| File | Perubahan |
|---|---|
| `docs/internal/planning/TASK_25.md` §3 | Baris P22 diperbaiki 5/8 → **7/8** dengan batas yang benar (P22-006 dan P22-008 sudah tutup 2026-12-10); total fase 83/89 → **85/89** dengan empat gate terbuka; header status menyesuaikan daftar gate dengan catatan penutupan pasca-T25.8. §6 sengaja tidak diubah: header TASK_25 menyatakannya sebagai catatan historis per T25.8 (saat itu 83/89), dan koreksi historis akan memalsukan record tersebut |
| `docs/internal/planning/TASK.md` §3.2 | Baris crosswalk P22-008 kini menyatakan tutup 2026-12-10 dengan sign-off pemilik (sebelumnya masih berbunyi menunggu keputusan); baris indeks TASK_31 kini mencatat readiness T31.0–T31.6 dan run independent-host yang tertunda. Angka kanonik 85/89 dan 7/8 per fase di §3.1/TASK.md tidak berubah karena sudah benar |
| `docs/internal/planning/TASK_18.md` header | Status lama ("benchmarks and release report open") diganti keadaan sebenarnya: hanya verifikasi separate-host (T18.3/P22-005) yang terbuka; P22-006/P22-008 tutup 2026-12-10; butir soak T18.4 dinyatakan tetap terpisah belum dicentang (lihat §4) |
| `docs/internal/planning/TASK_17.md` | Pointer evidence T31.1/T31.2/T31.3/T31.6 ditambahkan pada T17.7 tanpa mengubah status item eksekusi host-terpisah |
| `docs/internal/planning/TASK_23.md` | Pointer duplicate-enroll T31.5 ditambahkan pada butir T23.7 tanpa mengubah statusnya |

Tidak disentuh, dengan sengaja: checkbox `P21-008`/`P22-005`/
`P27-008` (dan padanannya T17.7, T18.3, T23.7, DoD TASK_17 butir 4,
DoD TASK_23) tetap `[ ]`; halaman usage gateway dan
`FLEET_QUALIFICATION.md` tetap menyatakan multi-host belum
terverifikasi; §6 TASK_25 tetap sebagai record historis T25.8.

## 3. Sign-off P22-008 (butir T31.7 ke-4)

Sudah terpenuhi sebelum TASK_31 dimulai dan **tidak** diulang:
sign-off final pemilik repo tercatat 2026-12-10 menutup P22-008
(`TASK.md` P22-008 `[x]`; commit `e6268d2`; laporan di
`docs/internal/audit/P22_QUALIFICATION.md`). Redaksi butir T31.7
telah dikoreksi pada T31.0 menjadi kewajiban mengutip, bukan
memperoleh ulang. Pada penutupan kelak, kutipan itu dimasukkan ke
evidence record TASK_31 §6 apa adanya.

## 4. Inkonsistensi residual yang ditemukan (di luar kewenangan T31.7)

- **TASK_18 T18.4 soak vs TASK.md P22-007**: butir detail T18.4
  (long-duration soak/FD/mapping/cache/worker leak) masih `[ ]`
  dengan catatan "bukti soak durasi panjang nyata belum dicatat",
  sementara P22-007 pada TASK.md sudah `[x]` dengan bukti soak 30s
  yang tercatat. Keduanya tidak dapat sama-sama tepat tanpa
  kualifikasi: pemilik TASK_18 perlu memutuskan apakah bukti 30s
  itu menutup butir T18.4-centerai atau T18.4 menuntut durasi/
  cakupan lebih. T31.7 tidak mengubah keduanya karena di luar
  gate separate-host; dicatat di sini agar tidak hilang.
- **TASK_25 §6 angka historis** (83/89, enam gate) tetap berbeda
  dari §3 sekarang (85/89) secara disengaja sebagai record per
  T25.8; pembaca harus mengikuti catatan header.

## 5. Checklist flip mekanis per gate (saat evidence dua-host tiba)

Dilakukan dalam satu perubahan per gate, dengan evidence record
baru di `docs/internal/audit/` yang menunjuk run persis
(commit SHA, inventaris host, perintah, hasil per operasi dan
per trial kegagalan, per audit T31.6 §3):

**P21-008** — centang TASK.md P21-008 (+baris §3.1 menjadi 8/8,
total 85→86), centang T17.7 item eksekusi dan DoD TASK_17 butir 4,
perbarui header status TASK_17, angka §3 TASK_25, dan batas
terpublikasi halaman usage gateway (4 bahasa) ke topologi yang
terbukti persis.

**P22-005** — centang TASK.md P22-005 (P22 menjadi 8/8, total
bertambah lagi), centang T18.3 butir separate-host, perbarui
header TASK_18 dan readiness report TASK_18 bila masih menyebut
separate-host belum tersedia, angka §3 TASK_25. Evidence harus
run-nya sendiri; PASS P21-008 tidak otomatis mengisi butir ini.

**P27-008** — centang TASK.md P27-008 (P27 menjadi 8/8), centang
T23.7 item eksekusi dan DoD TASK_23, perbarui header TASK_23
(status selesai bila tidak ada butir terbuka lain), naikkan baris
multi-host `FLEET_QUALIFICATION.md` hanya untuk pasangan/topologi
yang terbukti, angka §3 TASK_25.

**Penutupan TASK_31** — setelah ketiga gate (atau keputusan
pemilik untuk menutup workstream tanpa itu, yang harus tertulis):
centang butir T31.7 yang tersisa, masukkan kutipan sign-off
P22-008 §3, perbarui header status TASK_31/TASK.md §3.2, dan
nilai sisa gate P24-008 secara terpisah (bukan bagian TASK_31;
total akhir menjadi 88/89 bila hanya P24-008 yang tersisa).

## 6. Penilaian exit criteria TASK_31 §5 saat ini

| Exit criterion | Terpenuhi? |
|---|---|
| Independent physical hosts communicate using declared authenticated transport | **Belum** — tidak ada Host B (T31.1) |
| Gateway/collective flows pass on declared topology with repeatable evidence | **Belum** — rehearsal loopback saja (T31.3/T31.4) |
| Failure/timeout/cancellation/recovery match documented contracts | Pada loopback/rehearsal; **belum** antar-host |
| Fleet lifecycle claims limited to exercised operations | Ya — klaim tetap dibatasi; lifecycle antar-host belum dieksekusi sama sekali |
| P21-008/P22-005/P27-008 closed only with own evidence; P22-008 sign-off cited | Gate belum ditutup (benar); sitasi sign-off disiapkan §3 |
| Public docs state tested topology and remaining limitations | Ya — usage gateway dan FLEET_QUALIFICATION menyatakan batasnya; tidak berubah sesi ini |

## 7. Verifikasi sesi ini

Tidak ada perubahan kode atau perilaku pada subtask ini;
verifikasi adalah konsistensi dokumen:

```text
powershell -NoProfile -ExecutionPolicy Bypass -File .github/scripts/validate-docs.ps1
# lulus (dijalankan setelah edit sinkronisasi).
```

Hitung ulang fase: P18 9/9, P19 8/8, P20 8/8, P21 7/8, P22 7/8,
P23 8/8, P24 7/8, P25 8/8, P26 8/8, P27 7/8, P28 8/8 = **85/89**,
selaras antara TASK.md §3.1 dan TASK_25 §3 setelah sinkronisasi.

## 8. Batas klaim

T31.7 pada kondisi environment saat ini selesai sebagai
inventaris + sinkronisasi; penutupan gate oleh definisi
workstream TASK_31 belum terjadi dan tidak diklaim di dokumen
mana pun. Setiap perubahan status gate sebelum evidence
separate-host tercatat akan menjadi klaim palsu menurut
guardrail TASK_25 §2.
