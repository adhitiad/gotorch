# Catatan Implementasi T23.3 — Versioned Deployment & Configuration

Tanggal: 2026-12-09. Kanonik: TASK_23.md T23.3 / TASK.md P27-004.
Audit kontrak eksisting: `TASK_23_AUDIT_T23.0.md`; enrollment:
`TASK_23_AUDIT_T23.1.md`; readiness/placement: `TASK_23_AUDIT_T23.2.md`.

## 1. Yang dibangun

- `DeploymentManifest` (`deployment.go`): schema v1 untuk satu grup —
  `Revision` (biner/konfigurasi/model) memakai tipe fleet yang sama
  dengan desired/observed state, platform target, API version,
  min runtime version, resources minimum, dan signature opsional.
- Signature: Ed25519 atas SHA-256 JSON kanonis payload tanpa signature
  (`Digest()`), nilai hex 64-byte, diverifikasi oleh
  `RegistryTrustDeploymentVerifier` yang mendelegasikan ke
  `registry.Ed25519Verifier` + `registry.TrustRoot` yang sudah ada
  (konvensi yang sama dengan registry: algorithm string, public key
  hex, revoked flag). Rotasi kunci = entri KeyID baru ditambah;
  pencabutan = root Revoked/dihapus.
- `DeploymentService.Apply` (`deployment_service.go`): transaksional
  di control plane — validasi struktur → signature (wajib kecuali mode
  AllowUnsigned eksplisit) → desired+group ada → preflight → satu
  PutDesired generation+1 dengan fencing penuh. Kegagalan di titik
  mana pun tidak mengubah desired state, record, maupun riwayat.
- Preflight: API version harus sama dengan yang didukung (1);
  setiap revisi model harus dikenal ManifestSource bila dikonfigurasi;
  pada report grup terkait: platform sama persis, runtime >= minimum
  (pembanding versi titik dengan semantik sama seperti
  `registry.ResolveManifest`), memori dan konteks memenuhi resources.
- Readiness (`deployment_readiness.go`): `ReportWorkerRevision`
  mencatat revisi+generation yang diakui instance; deployment
  `ready` hanya bila instance yang cocok mencapai jumlah replicas
  desired. Update parsial (termasuk revisi benar pada generation
  basi) tetap `pending` dengan daftar lagging eksplisit.
- Rollback (`deployment_rollback.go`): target = record known-good
  terakhir selain yang aktif; diterapkan ulang transaksional
  generation+1 dengan `RolledBackFrom` dicatat. KnownGood terpasang
  sebagai latch satu arah saat deployment mencapai ready.
- Audit: event apply/rollback (ok/denied/error + alasan tertutup)
  tanpa isi manifest penuh dan tanpa secret.

## 2. Keputusan dan alasan

- **Digest atas payload tanpa signature, bukan atas seluruh struct.**
  Menyertakan field signature dalam digest akan sirkuler. Payload
  kanonis dengan revisi ternormalisasi membuat urutan model tidak
  memengaruhi digest, konsisten dengan `CapabilityDescriptor.Digest`
  di gateway.
- **Unsigned ditolak secara default, diizinkan hanya eksplisit.**
  Manifest draf boleh tidak bertanda tangan secara struktural, tetapi
  apply menolaknya kecuali operator mengaktifkan `AllowUnsigned`
  (mode lokal/test yang terlihat di record sebagai
  `SignatureState=unsigned`). Tidak ada jalur diam-diam.
- **Secrets secara struktural tidak dapat masuk manifest.** Tidak ada
  field isi konfigurasi; `ConfigRevision` adalah token nama revisi
  artefak eksternal dengan charset ketat (JSON inline, spasi, dan
  pasangan nilai gagal validasi — diuji). Pengambilan isi konfigurasi
  oleh worker tetap lewat scoped credential provider milik aplikasi
  (TASK_22), bukan lewat manifest.
- **Transaksi = desired-state fencing, bukan dua fase custom.**
  Store.PutDesired sudah memberikan generation fencing (tolak basi,
  konflik pada generation sama). Apply membangun desired utuh
  berikutnya dan menerbitkannya sekali; record deployment hanya
  dicatat sesudah sukses. Maka control plane atomik tanpa protokol
  tambahan. Eksekusi nyata di worker (fetch+apply+drain) adalah T23.4.
- **Known-good adalah latch, bukan hitungan.** Begitu deployment
  pernah ready, ia known-good selamanya (sampai terpotong batas
  riwayat). Rollback tidak pernah menyasar deployment yang belum
  pernah ready — target yang belum terbukti bukan tempat berlindung.

## 3. Batas klaim T23.3

Terbukti pada lapisan kontrak: manifest berversi/tertanda tangan
diverifikasi terhadap trust root; preflight menolak platform/API/
runtime/resource/model yang tak cocok sebelum desired state bergerak;
setiap worker melaporkan revisi eksak (biner/konfigurasi/model +
generation diakui) dan update parsial tidak menjadi ready;
previous-known-good dapat di-rollback secara transaksional.
Belum terbukti: eksekusi rollout/graceful drain di worker (T23.4),
distribusi artefak biner/konfigurasi ke host (jalur transport), dan
persistensi lintas-restart untuk record deployment.
