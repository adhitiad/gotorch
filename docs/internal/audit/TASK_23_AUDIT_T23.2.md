# Catatan Implementasi T23.2 — Capability, Readiness & Placement Reconciliation

Tanggal: 2026-12-09. Kanonik: TASK_23.md T23.2 / TASK.md P27-003.
Audit kontrak eksisting: `TASK_23_AUDIT_T23.0.md`.

## 1. Yang dibangun

- `CapabilityReport` (`capability_report.go`): advertisement worker per
  model — runtime version, arsitektur, tokenizer, kuantisasi, dtype
  (wajib tidak kosong), operator, fitur, context limit, platform,
  memori, konkurensi, waktu laporan. Tanpa field eksplisit ini,
  pemeriksaan registry lolos permisif; fleet menutup lubang itu dengan
  validasi fail-closed.
- `ReadinessSnapshot` (`readiness.go`): empat dimensi terpisah —
  process liveness, worker readiness, model readiness per
  (model, revisi), draining. `EligibleFor` menuntut semuanya.
- `CapabilityReconciler` (`capability.go`): verdict
  `compatible|incompatible|stale` + `Eligible` + `Quarantine` + kode
  alasan tertutup. Kompatibilitas inti memakai
  `registry.ResolveManifest` apa adanya (status, arsitektur, tokenizer,
  dtype, konteks, versi runtime); fleet memeriksa sendiri kuantisasi
  terdeklarasi, required ops, dan required features karena
  `ResolveManifest` melewatkan ketiganya bila daftar capabilities
  kosong dan menuntut semua metode kuantisasi manifest hadir bila
  diisi — keduanya bukan semantik placement fleet.
- `EligibleWorkers` (`placement.go`): memasangkan report↔readiness,
  menerapkan verdict, query (revisi, platform, konteks, memori,
  kuantisasi, operator/dtype wajib), dan `PlacementPolicy` opsional
  milik aplikasi. Error policy membatalkan query, tidak dianggap izin.
  Worker tanpa snapshot readiness tersaring tanpa karantina
  (ketiadaan bukti ≠ korupsi).
- `QuarantineLedger` (`quarantine.go`): karantina tidak pernah bersih
  otomatis oleh verdict kompatibel berikutnya; hanya `Clear` eksplisit
  (rekualifikasi). `Reconcile` murni tidak memutasi ledger;
  `ReconcileAndRecord` dan `EligibleWorkers` yang mencatat.

## 2. Keputusan dan alasan

- **Reuse `ResolveManifest`, bukan logika kompatibilitas kedua.**
  Fleet hanya menambahkan pemeriksaan yang semantiknya berbeda
  (keanggotaan kuantisasi terdeklarasi, required ops/features) dan
  gerbang freshness/readiness/quarantine.
- **Status ≠ Eligible.** Status menyatakan kompatibilitas capability
  terhadap manifest. Worker loading/draining bisa berstatus
  `compatible` tetapi `Eligible=false` — routing hanya membaca
  `Eligible` (placement), sehingga worker tak siap tidak pernah
  menerima pekerjaan baru walau advertisement-nya jujur.
- **Stale bukan karantina.** Report/snapshot basi (termasuk timestamp
  masa depan di luar skew 1 menit) menurunkan status ke `stale` dan
  menyingkirkan dari placement, tetapi tidak mengkarantina: worker
  lambat/terputus adalah ranah T23.5, bukan bukti korupsi.
- **ManifestSource adalah interface; MapManifestSource referensi.**
  Sumber durable berbasis `ModelRegistry`/`LocalProvider` + bundle
  manifest adalah wiring aplikasi (fleet tidak melakukan IO registry).
  Peta in-memory cukup untuk controller lokal dan pengujian kontrak.
- **Gateway verifier tetap gerbang data-plane.** `gateway.Directory`
  dengan `Verifier` (mis. `PinnedRevisionVerifier`) tetap memeriksa
  registrasi serving; fleet reconciliation adalah gerbang control-plane
  kedua dengan semantik manifest penuh + karantina. Fleet tidak
  menggantikan keduanya.

## 3. Celah wiring yang dicatat jujur

- `gateway.CapabilityDescriptor` saat ini tidak membawa DTypes,
  RuntimeVersion, atau Features. Sebelum placement fleet dapat
  mengatur worker gateway sungguhan, lapisan atas harus membangun
  adapter yang mengisi `CapabilityReport` dari introspeksi runtime
  worker (`registry.RuntimeCapabilities` adalah bentuk sumbernya)
  dan memetakan `gateway.ModelState` ke `ModelReadinessState`
  (nilai tekstual sengaja sama). Pekerjaan wiring ini termasuk
  T23.6 (operator tooling/control-plane API), bukan T23.2.
- `Eligible` fleet belum di-wire ke router gateway: routing lokal
  gateway tidak berubah pada tahap ini. Klaim acceptance T23.2 adalah
  pada lapisan kontrak placement fleet.

## 4. Batas klaim T23.2

Terbukti: advertisement tak kompatibel/korup/basi dikeluarkan dari
placement fleet sebelum pekerjaan baru (verdict `Eligible=false`
disaring oleh placement), dan yang tak kompatibel/korup masuk
karantina ledger sampai rekualifikasi eksplisit. Belum terbukti:
wiring gateway sungguhan, rollout deployment nyata (T23.3/T23.4),
dan deteksi kegagalan runtime (T23.5).
