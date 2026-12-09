# Catatan Implementasi T23.1 — Worker Bootstrap & Secure Enrollment

Tanggal: 2026-12-09. Kanonik: TASK_23.md T23.1 / TASK.md P27-002.
Audit kontrak eksisting ada di `TASK_23_AUDIT_T23.0.md`; dokumen ini
mencatat keputusan implementasi T23.1 beserta batas klaimnya.

## 1. Alur enrollment

1. Aplikasi membagikan `BootstrapConfig` minimal ke proses worker:
   cluster, group, instance, trust domain, endpoint enrollment
   opsional, dan expected generation opsional. Config tidak memuat
   secret (`ParseBootstrapConfig`: batas 8 KiB, field tak dikenal dan
   data sisa ditolak, endpoint dengan kredensial tertanam ditolak).
2. Operator menerbitkan secret bootstrap sekali pakai lewat
   `credential.Manager` (TASK_22): kind service, WorkerID terikat ke
   instance, tenant sesuai pemetaan trust domain, action tunggal
   `fleet:enroll`, dengan TTL.
3. Worker menyajikan secret bootstrap + requestID lewat jalur
   terautentikasi milik aplikasi. `EnrollmentService.Enroll`
   memverifikasi berurutan: desired state ada dan cluster cocok;
   expected generation bukan basi; group termasuk desired state;
   trust domain terpetakan eksplisit ke tenant; instance belum punya
   enrollment aktif yang belum kedaluwarsa; secret mengautentikasi
   sebagai credential aktif (bukan `ViaPreviousSecret`) dengan kind
   service, WorkerID = instance, tenant = tenant trust domain, dan
   action `fleet:enroll`.
4. Layanan menerbitkan credential worker baru (`fleet:report`, TTL
   operator 1 jam–30 hari menurut konfigurasi) lewat manager yang
   sama, menyimpan `EnrollmentRecord` tanpa secret, dan mengembalikan
   secret tepat satu kali lewat `credential.IssuedCredential`.

## 2. Keputusan dan alasan

- **Manager, bukan Provider polos.** Enrollment butuh Issue/Rotate/
  Revoke, jadi dependensinya `credential.Manager`. Wiring ke secret
  manager eksternal tetap lewat interface yang sama.
- **Secret hasil rotasi ditolak di semua gerbang fleet.**
  Overlap rotasi milik provider tetap ada untuk pemakai credential
  lain, tetapi gerbang fleet (enroll/authenticate/rotate/revoke)
  menolak `ViaPreviousSecret`: rotasi fleet dimediasi layanan dan
  secret baru sudah di tangan pemanggil yang terautentikasi, jadi
  jendela overlap hanya memperpanjang umur secret lama tanpa manfaat.
- **Idempotensi tanpa pemulihan secret.** requestID + fingerprint
  (config kanonis + hash secret yang disajikan) membuat replay persis
  mengembalikan record yang sama tanpa secret baru; fleet tidak pernah
  menyimpan secret sehingga secara struktural tidak dapat
  mengeluarkannya lagi. requestID terpakai ulang dengan isi berbeda
  adalah konflik eksplisit, bukan overwrite senyap.
- **Duplikat aktif ditolak; kedaluwarsa/dicabut membuka enrollment
  ulang.** Record kedaluwarsa tidak memblokir enrollment baru dengan
  requestID baru (jalur pemulihan credential kedaluwarsa, karena
  provider menolak rotasi credential kedaluwarsa). Record dicabut
  juga tidak memblokir, dengan syarat secret bootstrap yang disajikan
  adalah secret aktif yang sah.
- **Revocation butuh operator.** Secret worker sendiri tidak cukup;
  pencabutan mensyaratkan credential dengan action `fleet:revoke`
  dan memanggil `Manager.Revoke`, sehingga penolakan berlaku di
  provider maupun di record lokal. Revoke idempoten.
- **Trust domain → tenant adalah peta eksplisit layanan.**
  Config worker hanya menyatakan trust domain; ia tidak dapat
  mengklaim tenant. Pemetaan domain→tenant diberikan operator saat
  konstruksi layanan dan divalidasi.
- **Seluruh mutasi enrollment di bawah satu lock tulis.** Enrollment
  adalah operasi control-plane yang jarang; atomisitas check-then-
  issue mencegah dua credential aktif untuk instance yang sama.
  `AuthenticateWorker` membaca di bawah lock baca setelah provider
  mengautentikasi.
- **Audit tanpa secret.** Setiap percobaan enroll/rotate/revoke
  menghasilkan `EnrollmentAuditEvent` (outcome ok/denied/error +
  kategori alasan tertutup) ke `EnrollmentAuditSink` aplikasi, yang
  dapat me-wire ke `src/audit`. Sink tidak boleh memanggil balik
  layanan.

## 3. Batas klaim T23.1

- Layanan berjalan in-process dengan record in-memory: belum ada
  endpoint jaringan, belum ada pencocokan sertifikat transport
  (mTLS peer adalah milik lapisan gateway/distributed dan wiring-nya
  pekerjaan berikutnya), dan belum ada persistensi lintas-restart.
- `AuthenticateWorker` adalah gerbang kontrak fleet; belum di-wire ke
  jalur serving gateway. Klaim "worker terautentikasi dapat melapor"
  menunggu wiring tersebut pada tahap berikutnya.
- Pencabutan tenant massal tersedia di provider (`RevokeTenant`)
  tetapi belum diekspos sebagai operasi fleet; penambahan operasi
  tenant-level menunggu kebutuhan T23.6.
